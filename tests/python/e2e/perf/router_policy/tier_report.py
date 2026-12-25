"""Portable calibration artifacts. Only consume captures after full validation."""

from __future__ import annotations

import csv
from copy import deepcopy
import hashlib
import json
import math
import shutil
from collections import defaultdict

if __package__:
    from . import tier_calibration as cal, tier_profile
else:
    import tier_calibration as cal
    import tier_profile


def quantiles(samples):
    """Weighted inverse CDF on observed values, with no interpolation."""
    samples = sorted(samples)
    total = math.fsum(w for _, w in samples)
    values = {}
    for q in (25, 50, 75):
        mass = 0
        for value, weight in samples:
            mass += weight
            if mass >= total * (q / 100):
                values[f"p{q}"] = value
                break
    return values


def curves(report):
    tier = report["tier"]
    flag = "--kv-penalty-" + tier_profile.FLAGS[tier]
    groups = defaultdict(list)
    for row in report.get("results", []):
        if "analysis_mix" in report and "request_fraction" not in row:
            continue
        n, _, c = row["cell"]
        groups[n, c].append(row)
    for (length, size), rows in sorted(groups.items()):
        rows.sort(key=lambda r: r["cell"][1])
        cross = cal.crossings(rows, tier)[0]
        pts = []
        for row, (prefix, sign) in zip(rows, cross["points"], strict=True):
            pts.append(
                dict(
                    prefix_tokens=prefix,
                    sign=sign,
                    action=row["action"],
                    ratio=row.get("savings_ratio"),
                    ci95=row.get("ratio_ci95"),
                    request_fraction=row.get("request_fraction"),
                )
            )
        group = dict(**cross, curve=pts, profitable_ratio=None, replay_flags=[])
        # Failed short-prefix ratios do not invalidate a complete winning
        # tail. Never silently discard a missing value inside that tail.
        start = cross["sustained_win_from"]
        tail = [p for p in pts if start is not None and p["prefix_tokens"] >= start]
        if len(pts) < 2 or any(p["ratio"] is None for p in (tail or pts)):
            group["summary_status"] = "insufficient_coverage"
        elif all(p["sign"] == "loss" for p in pts):
            group["summary_status"] = "all_tested_points_slower"
            group["replay_flags"] = [f"{flag} 0.0"]
        elif cross["status"] in ("bracketed", "no_lower_loss"):
            weighted = tail[0]["request_fraction"] is not None
            group.update(
                summary_status="observed_wins",
                weighting="request_share" if weighted else "equal_grid",
                profitable_ratio=quantiles(
                    [
                        (p["ratio"], p["request_fraction"] if weighted else 1)
                        for p in tail
                    ]
                ),
            )
            group["replay_flags"] = sorted(
                {
                    f"{flag} {row[tier + '_credit']}"
                    for row in rows
                    if row["cell"][1] >= start
                    and row["action"] == "CANDIDATE_FOR_REPLAY"
                }
            )
        else:
            group["summary_status"] = cross["status"]
        yield group


def enrich(report):
    report["credit_curves"] = list(curves(report))
    report["decision_design"] = (
        "stratified_aligned"
        if report["schema"] == cal.STRATIFIED
        else "legacy_quartiles_and_midpoint"
    )
    for row in report.get("results", []):
        for phase in ("holdout", "boundary"):
            if phase not in row:
                continue
            part = row[phase]
            if "candidate" in part:
                part["changed_decision_rate"] = part["strict_flips"] / part["rounds"]
            for label in ("current", "candidate", "no_credit", "full_credit"):
                if label in part:
                    part[label]["excess_ttft_ms"] = part[label]["regret_ms"]
    return report


def markdown(report):
    tier = report["tier"]
    flag = "--kv-penalty-" + tier_profile.FLAGS[tier]
    lines = [
        f"# {tier_profile.FLAGS[tier].title()} calibration on one isolated worker",
        "",
        f"**Keep the deployed credit.** Current `{flag} {report['current_credit']}`, Router default {report['router_default']}.",
        f"Model `{report['model']}` at `{report['revision']}`, {report['dtype']}, {report['hardware']}, vLLM {report['vllm']}.",
        f"Evidence `{report['status']}`. Decision sampling `{report['decision_design']}`.",
        "",
        "Ratios measure the fraction of GPU savings retained. Only a separate multi-worker replay can establish service benefit.",
    ]
    if not report.get("results"):
        lines += ["", "No credit estimate. Only functional evidence is available."]
    if "analysis_mix" in report:
        lines += [
            "",
            "The curves and traffic comparison use the selected mix. The tables below them retain all measured cells for audit.",
        ]
    for group in report["credit_curves"]:
        lines += [
            "",
            f"## {group['length']} input tokens at concurrency {group['concurrency']}",
            "",
            f"Crossover (tokens) {group['bracket_tokens'] or group['status']}. Summary `{group['summary_status']}`.",
        ]
        summary = group["profitable_ratio"]
        if summary:
            lines += [
                f"Observed winning tail ({group['weighting']}) p25 / median / p75 = "
                + " / ".join(f"{v:.4f}" for v in summary.values())
                + "."
            ]
        if group["replay_flags"]:
            lines += [
                "Replay only " + ", ".join(f"`{f}`" for f in group["replay_flags"])
            ]
        lines += [
            "",
            "| Prefix | Savings sign | Ratio [95% CI] | Decision |",
            "| ---: | --- | --- | --- |",
        ]
        for p in group["curve"]:
            ratio = (
                "withheld"
                if p["ratio"] is None
                else f"{p['ratio']:.4f} {tier_profile.ci(p['ci95'])}"
            )
            lines.append(
                f"| {p['prefix_tokens']} | {p['sign']} | {ratio} | {p['action']} |"
            )
    if report.get("results"):
        lines += [
            "",
            "## Matched paths",
            "",
            "| Input / cached / burst | Path | Mean ms | p95 ms | Requests/s |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
        for row in report["results"]:
            if row["status"] != "verified":
                continue
            for mode in ("cold", "gpu", tier):
                s = row[mode]
                lines.append(
                    f"| {list(row['cell'])} | {mode} | {s['mean_ms']:.3f} | {s['p95_ms']:.3f} | {s['requests_per_second']:.2f} |"
                )
        lines += [
            "",
            "## Equal-load counterfactuals",
            "",
            "Strict changes exclude ties. Excess TTFT is the mean gap to the faster measured path in each paired burst. Positive gain favors the candidate.",
            "In the holdout, candidate excess must also be no higher than either the zero or full credit control.",
            "",
            "| Input / cached / burst | Sample | Candidate | Changed | Ties | Current excess ms | Candidate excess ms | Zero excess ms | Full excess ms | Gain ms [95% CI] |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
        for row in report["results"]:
            for phase in ("holdout", "boundary"):
                g = row.get(phase, {})
                if "candidate" in g:
                    lines.append(
                        f"| {list(row['cell'])} | {phase} | {g['candidate']['weight']:.4f} "
                        f"| {g['strict_flips']}/{g['rounds']} ({g['changed_decision_rate']:.1%}) "
                        f"| {g['ties']} | {g['current']['regret_ms']:.3f} "
                        f"| {g['candidate']['regret_ms']:.3f} | {g['no_credit']['regret_ms']:.3f} "
                        f"| {g['full_credit']['regret_ms']:.3f} | {g['gain_ms']:.3f} "
                        f"{tier_profile.ci(g['gain_ci95_ms'])} |"
                    )
    lines += [
        "",
        "## Settings and exclusions",
        "",
        "```text",
        tier_profile.describe(report).rstrip(),
        "```",
        "",
    ]
    return "\n".join(lines)


def csv_rows(source):
    """One row per request. Transfer counters are per burst, never per request."""
    next(source)
    for line in source:
        t = json.loads(line)
        for mode, b in t["paths"].items():
            for i, r in enumerate(b["rows"]):
                yield dict(
                    phase=t["phase"],
                    seed=t["seed"],
                    round=t["round"],
                    path=mode,
                    request=i,
                    input_tokens=b["length"],
                    prefix_tokens=b["prefix"],
                    concurrency=b["concurrency"],
                    cached_tokens=r["cached"],
                    first_token=r["token"],
                    ttft_ms=r["ttft"],
                    burst_seconds=b["seconds"],
                    burst_load_bytes=b["counters"]["kv_offload_load_bytes"],
                    burst_load_seconds=b["io"]["gpu_seconds"],
                    burst_storage_bytes=sum(
                        read["read_bytes"]
                        for read in b.get("reads", [])
                        if read["read_bytes"] is not None
                    )
                    if b.get("reads")
                    and all(x["read_bytes"] is not None for x in b["reads"])
                    else None,
                    burst_transfer_seconds=b["io"].get(
                        "fs_seconds", b["io"].get("network_seconds")
                    ),
                    burst_queue_seconds=b["io"].get("queue_seconds"),
                )


def export(raw, report, out):
    out.mkdir()
    shutil.copyfile(raw, out / "samples.jsonl")
    with (out / "samples.jsonl").open(encoding="utf-8") as source, (
        out / "samples.csv"
    ).open("x", newline="", encoding="utf-8") as dest:
        rows = csv_rows(source)
        first = next(rows)
        writer = csv.DictWriter(dest, fieldnames=list(first))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)
    report = enrich(deepcopy(report))
    report["samples_sha256"] = hashlib.sha256(
        (out / "samples.jsonl").read_bytes()
    ).hexdigest()
    tier = tier_profile.FLAGS[report["tier"]]
    cmd = f"python3 calibrate.py run --profile deployment.json --tiers {tier} --out repeat"
    if tier == "disk":
        cmd += " --root ."
    if tier == "external":
        cmd = (
            "# Start the matching dedicated Store owner first (see CALIBRATION.md).\n"
            + cmd
        )
    if report["smoke_only"]:
        cmd += " --smoke-only"
    if "analysis_mix" in report:
        (out / "mix.json").write_text(
            json.dumps(report["analysis_mix"], indent=2) + "\n", encoding="utf-8"
        )
        cmd += (
            "\n# Copy mix.json alongside deployment.json before running.\n"
            f"python3 calibrate.py report repeat/{tier}.jsonl --mix mix.json --out weighted"
        )
    report["repeat_command"] = cmd
    for name, obj in (("deployment", report["deployment"]), ("report", report)):
        (out / f"{name}.json").write_text(
            json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    (out / "report.md").write_text(
        markdown(report)
        + "\n## Repeat from the tool directory\n\nCopy deployment.json to the tool directory and use a fresh output path on matching hardware.\n\n```bash\n"
        + cmd
        + "\n```\n",
        encoding="utf-8",
    )

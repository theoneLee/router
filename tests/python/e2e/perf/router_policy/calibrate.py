"""Plan, run and replay isolated tier calibration from a source checkout."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

if __package__:
    from . import (
        disk_credit,
        external_credit,
        host_credit,
        tier_profile,
        tier_replay,
        tier_report,
    )
else:
    import disk_credit
    import external_credit
    import tier_report
    import host_credit
    import tier_profile
    import tier_replay

HERE = Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    with path.open("x", encoding="utf-8") as f:
        print(json.dumps(data, indent=2, allow_nan=False), file=f)


def resolve(args):
    profile = load(args.profile)
    if args.workload:
        profile["workload"] = load(args.workload)
    workload = profile["workload"]
    if not isinstance(workload, dict):
        raise ValueError("workload must be an object")
    if args.hit_ratios or args.prefix_tokens:
        workload.pop("prefix_tokens", None)
        workload.pop("hit_ratios", None)
    for key in (
        "input_lengths",
        "hit_ratios",
        "prefix_tokens",
        "concurrency",
        "seed",
        "repeats",
    ):
        if getattr(args, key) is not None:
            workload[key] = getattr(args, key)
    cells = tier_profile.plan(profile)
    scenarios = workload.get("scenarios")
    matrix = []
    for i, (n, p, c) in enumerate(cells):
        row = dict(
            input_tokens=n, prefix_tokens=p, effective_hit_ratio=p / n, concurrency=c
        )
        if scenarios:
            row.update(name=scenarios[i]["name"], weight=scenarios[i]["weight"])
        matrix.append(row)
    if (profile["offloading"]["backend"] == "mooncake") != (
        "external" in args.tiers
    ) or ("external" in args.tiers and len(args.tiers) != 1):
        raise ValueError("use a dedicated Mooncake profile with --tiers external")
    if len(set(args.tiers)) != len(args.tiers):
        raise ValueError("duplicate tier")
    # Smoke is a singleton. Each measured round runs three timed paths.
    # Matrix + holdout are fixed, boundary depends on the measured fit.
    repeats = 0 if args.smoke_only else workload["repeats"]
    cost = {}
    for tier in args.tiers:
        requests = repeats * sum(c for _, _, c in cells)
        tokens = repeats * sum(n * c for n, _, c in cells)

        def bounds(volume, smoke):
            return [
                3 * smoke + 6 * volume,
                (4 if tier == "disk" else 3) * smoke + 9 * volume,
            ]

        cost[tier] = dict(
            timed_requests=bounds(requests, 1),
            timed_input_tokens=bounds(tokens, cells[0][0]),
        )
    return dict(
        deployment=profile,
        matrix=matrix,
        smoke_only=args.smoke_only,
        cost_if_completed=cost,
    )


def shared_memory(profile, *, launching, workers=1):
    """Check the configured budget before model loading, without resizing it."""
    if profile["offloading"]["backend"] != "native" or not Path("/dev/shm").is_dir():
        return
    free = shutil.disk_usage("/dev/shm").free
    requested = profile["offloading"]["cpu_kv_bytes"] * workers
    if free < requested:
        warning = (
            f"/dev/shm has {free / 2**20:.0f} MiB free on this host. "
            f"Configured CPU KV budget for {workers} worker(s) is {requested / 2**20:.0f} MiB. "
            "Provision matching shared memory or explicitly choose another profile."
        )
        if launching:
            raise ValueError(warning)
        print(warning, file=sys.stderr)


def run(args, plan):
    if "disk" in args.tiers and (not args.root or not args.root.is_dir()):
        raise ValueError("provide --root on the target filesystem for disk")
    args.out.mkdir()
    profile = args.out / "resolved.json"
    write(profile, plan["deployment"])
    write(args.out / "plan.json", plan)
    for tier in args.tiers:
        # Each vLLM process exits before starting another GPU owner.
        raw = args.out / f"{tier}.jsonl"
        cmd = [
            sys.executable,
            HERE / f"{tier}_credit.py",
            "scan",
            raw,
            "--profile",
            profile,
        ]
        if tier == "disk":
            cmd.extend(["--root", args.root])
        if args.smoke_only:
            cmd.append("--smoke-only")
        cmd.extend(["--export", args.out / tier])
        subprocess.run(cmd, check=True)


def read_capture(path, mix=None):
    with path.open(encoding="utf-8") as f:
        header = json.loads(f.readline())
        if "deployment" not in header:
            raise ValueError("use the original summarize command for legacy captures")
        reader = {"cpu": host_credit, "disk": disk_credit, "external": external_credit}[
            header["tier"]
        ]
        f.seek(0)
        if mix is None:
            return reader.summarize(map(json.loads, f))
        # Validate the entire capture (including adaptive phases) before
        # reusing any ordinary holdouts with a different request mix.
        records = list(map(json.loads, f))
        report = reader.summarize(records)
    if "results" not in report:
        raise ValueError("a mix requires a completed scan")
    tier_profile.fields(mix, ("scenarios",))
    workload = report["deployment"]["workload"]
    analysis = dict(**mix, repeats=workload["repeats"], seed=workload["seed"])
    cells = tier_profile.plan({**report["deployment"], "workload": analysis})
    rows = {tuple(row["cell"]): row for row in report["results"]}
    if not rows.keys() >= set(cells):
        raise ValueError("mix requests an unmeasured cell")
    groups = {cell: {"holdout": []} for cell in cells}
    for record in records[1:]:
        if record["phase"] == "holdout":
            path_data = record["paths"][report["tier"]]
            cell = tuple(path_data[k] for k in ("length", "prefix", "concurrency"))
            if cell in groups:
                groups[cell]["holdout"].append(record["paths"])
    for row in report["results"]:
        row.pop("scenario", None)
        row.pop("request_fraction", None)
    report["analysis_mix"] = mix
    tier_profile.traffic_summary(report, groups, rows=[rows[c] for c in cells])
    if report["schema"] == host_credit.cal.STRATIFIED:
        tier_report.enrich(report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("check", "run"):
        sub = commands.add_parser(name)
        sub.add_argument("--profile", required=True, type=Path)
        sub.add_argument(
            "--workload", type=Path, help="replace the workload with a JSON file"
        )
        sub.add_argument(
            "--tiers", nargs="+", choices=("host", "disk", "external"), default=["host"]
        )
        sub.add_argument("--input-lengths", nargs="+", type=int)
        prefixes = sub.add_mutually_exclusive_group()
        prefixes.add_argument("--hit-ratios", nargs="+", type=float)
        prefixes.add_argument("--prefix-tokens", nargs="+", type=int)
        sub.add_argument("--concurrency", nargs="+", type=int)
        sub.add_argument("--repeats", type=int)
        sub.add_argument("--seed", type=int)
        sub.add_argument("--smoke-only", action="store_true")
        if name == "run":
            sub.add_argument("--out", type=Path, required=True)
            sub.add_argument("--root", type=Path, help="disk scratch parent")
    sub = commands.add_parser(
        "storage-check", help="probe a scratch mount without loading a model"
    )
    sub.add_argument("--root", required=True, type=Path)
    sub = commands.add_parser("report")
    sub.add_argument("capture", type=Path)
    sub.add_argument("--json", action="store_true")
    sub.add_argument(
        "--mix", type=Path, help="reweight measured cells with a scenarios-only JSON"
    )
    sub.add_argument(
        "--out", type=Path, help="create a portable report directory from this capture"
    )
    tier_replay.add_options(commands)
    args = parser.parse_args()
    try:
        if args.command == "storage-check":
            with tempfile.TemporaryDirectory(dir=args.root) as tmp:
                result = disk_credit.disk_io.preflight(Path(tmp))
            print(
                json.dumps(
                    dict(mount=result, status="functional_only", disk_credit=None),
                    indent=2,
                )
            )
            return
        if args.command == "replay":
            report = read_capture(args.capture)
            if report["tier"] == "external":
                raise ValueError(
                    "AgentBench launcher supports only native Host and Disk workers"
                )
            if args.execute:
                shared_memory(
                    report["deployment"], launching=True, workers=args.workers
                )
            return tier_replay.prepare(report, args)
        if args.command == "report":
            report = read_capture(args.capture, load(args.mix) if args.mix else None)
            if args.out:
                tier_report.export(args.capture, report, args.out)
            print(
                json.dumps(report, indent=2, allow_nan=False)
                if args.json
                else tier_profile.describe(report),
                end="\n" if args.json else "",
            )
            return
        plan = resolve(args)
        shared_memory(plan["deployment"], launching=args.command == "run")
        print(json.dumps(plan, indent=2, allow_nan=False), flush=True)
        if args.command == "run":
            run(args, plan)
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        subprocess.CalledProcessError,
    ) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

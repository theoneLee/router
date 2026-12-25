"""Paired, offline calibration for dense prefixes on one idle worker."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from itertools import product
from statistics import fmean

SCHEMA = "tier-credit-v1"
STRATIFIED = "tier-credit-v2"
BLOCK_SIZE = 16


def scan_cells(args):
    chunk = BLOCK_SIZE * args.blocks_per_chunk
    if min(chunk, args.repeats, *args.concurrency) <= 0:
        raise ValueError("chunk size, repeats and concurrency must be positive")
    if args.seed < 0:
        raise ValueError("start with a nonnegative seed")
    cells = list(product(args.lengths, args.prefix_tokens, args.concurrency))
    if len(set(cells)) != len(cells):
        raise ValueError("duplicate cell")
    if any(p < 2 * chunk or p % chunk or p >= n for n, p, _ in cells):
        raise ValueError(
            "use aligned prefixes of at least two chunks and leave a suffix"
        )
    return sorted(cells)


def percentile(values, p):
    return sorted(values)[math.ceil(len(values) * p) - 1]


def interval(samples):
    return [percentile(samples, 0.025), percentile(samples, 0.975)]


def mismatches(batches):
    return sum(
        len({r["token"] for r in rows}) > 1
        for rows in zip(*(b["rows"] for b in batches.values()), strict=True)
    )


def latency(batch):
    return fmean(r["ttft"] for r in batch["rows"])


def savings(trials, tier):
    """Resample paired bursts, never individual requests within a burst."""
    pairs = []
    for trial in trials:
        cold = latency(trial["cold"])
        pairs.append((cold - latency(trial["gpu"]), cold - latency(trial[tier])))

    def means(rows):
        return tuple(map(fmean, zip(*rows)))

    gpu, saved = means(pairs)
    rng = random.Random(42)
    draws = [means(rng.choices(pairs, k=len(pairs))) for _ in range(1000)]
    gpu_ci = interval([g for g, _ in draws])
    stable = len(trials) >= 5 and gpu_ci[0] > 1
    return {
        "gpu_saved_ms": gpu,
        f"{tier}_saved_ms": saved,
        "gpu_saved_ci95": gpu_ci,
        f"{tier}_saved_ci95": interval([d for _, d in draws]),
        "savings_ratio": saved / gpu if stable else None,
        "ratio_ci95": interval([d / g for g, d in draws if g > 0]) if stable else None,
    }


def credited(length, prefix, weight):
    # Mirror PrefixEstimate::remaining_work for a single dense tier.
    return length - math.ceil(length - weight * prefix)


def stratified(first, last, step, rep, count):
    """Midpoints of equal-mass strata over the inclusive aligned grid."""
    levels = (last - first) // step + 1
    return first + step * ((2 * rep + 1) * levels // (2 * count))


def boundary(cell, weight, default, chunk, rep=None, count=None):
    """An aligned GPU rival strictly between scores. Exclude all ties."""
    length, prefix, _ = cell
    low, high = sorted(credited(length, prefix, w) for w in (weight, default))
    first = (low // chunk + 1) * chunk
    last = (high - 1) // chunk * chunk
    if first > last:
        return None
    if rep is not None:
        return stratified(first, last, chunk, rep, count)
    return first + (last - first) // (2 * chunk) * chunk


def decision(trial, tier, weight):
    """Expected share and excess mean TTFT. Give score ties half a vote."""
    other, gpu = trial[tier], trial["gpu"]
    score = credited(other["length"], other["prefix"], weight)
    rival = gpu["prefix"]
    share = 1.0 if score > rival else 0.5 if score == rival else 0.0
    delta = latency(other) - latency(gpu)
    return share, share * max(delta, 0) + (1 - share) * max(-delta, 0)


def compare(trials, tier, default, weight):
    weights = dict(default=default, no_credit=0, full_credit=1)
    if weight is not None:
        weights["candidate"] = weight
    report = {
        "rounds": len(trials),
        "gpu_prefixes": sorted({t["gpu"]["prefix"] for t in trials}),
    }
    choices = {}
    for label, w in weights.items():
        choices[label] = [decision(t, tier, w) for t in trials]
        shares, regrets = zip(*choices[label])
        report[label] = {
            "weight": w,
            f"{tier}_share": fmean(shares),
            "regret_ms": fmean(regrets),
        }
    if weight is not None:
        pairs = list(zip(choices["default"], choices["candidate"]))
        gains = [a[1] - b[1] for a, b in pairs]
        rng = random.Random(73)
        report.update(
            strict_flips=sum(abs(a[0] - b[0]) == 1 for a, b in pairs),
            ties=sum(0.5 in (a[0], b[0]) for a, b in pairs),
            gain_ms=fmean(gains),
            gain_ci95_ms=interval(
                [fmean(rng.choices(gains, k=len(gains))) for _ in range(1000)]
            ),
        )
    return report


def crossings(results, tier):
    """Bracket a transition only between tested points at fixed load and length."""
    groups = defaultdict(list)
    for row in results:
        length, prefix, size = row["cell"]
        sign = "unknown"
        if row["status"] == "verified" and row["rounds"] >= 5:
            lo, hi = row[f"{tier}_saved_ci95"]
            sign = "win" if lo > 0 else "loss" if hi < 0 else "uncertain"
        groups[length, size].append((prefix, sign))
    reports = []
    for (length, size), points in sorted(groups.items()):
        points.sort()
        wins = [p for p, s in points if s == "win"]
        losses = [p for p, s in points if s == "loss"]
        tail = []
        for prefix, sign in reversed(points):
            if sign != "win":
                break
            tail.append(prefix)
        bracket = None
        if wins and losses and min(wins) < max(losses):
            status = "non_monotonic"
        elif len(tail) < 2:
            status = "no_sustained_win"
        elif not losses:
            status = "no_lower_loss"
        else:
            status = "bracketed"
            bracket = [max(losses), min(tail)]
        reports.append(
            dict(
                length=length,
                concurrency=size,
                points=points,
                status=status,
                bracket_tokens=bracket,
                sustained_win_from=min(tail) if len(tail) >= 2 else None,
            )
        )
    return reports


def gpu_step(profile):
    # GPU hits only need a device block. Replay the original chunk-aligned
    # schedule for files captured before deployment profiles were added.
    return (
        BLOCK_SIZE
        if "deployment" in profile
        else BLOCK_SIZE * profile["blocks_per_chunk"]
    )


def schedule(profile):
    """Fixed controls before any adaptive probe. Never fit on held-out data."""
    length, prefix, _ = profile["cells"][0]
    yield ("smoke", 0, length, prefix, 1, prefix)
    chunk = gpu_step(profile)
    for phase in ("matrix", "holdout"):
        for rep in range(profile["repeats"]):
            for length, prefix, size in profile["cells"]:
                rival = prefix
                if phase == "holdout" and profile.get("schema") == STRATIFIED:
                    # Every tier prefix at this input length sees exactly the
                    # same rival distribution, independent of the fitted credit.
                    rival = stratified(
                        chunk, length - 1, chunk, rep, profile["repeats"]
                    )
                elif phase == "holdout":
                    fraction = (0.25, 0.5, 0.75)[rep % 3]
                    rival = max(chunk, int(prefix * fraction) // chunk * chunk)
                yield (phase, rep + 1, length, prefix, size, rival)


def plans(profile, groups, tier, default):
    yield from schedule(profile)
    if "schema" not in profile:  # Legacy triplets have only broad holdouts.
        return
    chunk = gpu_step(profile)
    for cell, phases in groups.items():
        matrix = phases["matrix"]
        if any(map(mismatches, matrix)) or (
            profile.get("schema") == STRATIFIED
            and any(map(mismatches, phases["holdout"]))
        ):
            continue
        ratio = savings(matrix, tier)["savings_ratio"]
        if ratio is None:
            continue
        for rep in range(profile["repeats"]):
            sampling = (
                (rep, profile["repeats"]) if profile["schema"] == STRATIFIED else ()
            )
            rival = boundary(cell, min(1, max(0, ratio)), default, chunk, *sampling)
            if rival is None:
                break
            yield ("boundary", rep + 1, *cell, rival)


def cell_summary(cell, groups, tier, default, scan):
    matrix = groups["matrix"]
    result = dict(cell=cell, rounds=len(matrix), status="verified")
    key = f"{tier}_credit"
    result[key] = None
    failures = {phase: sum(map(mismatches, trials)) for phase, trials in groups.items()}
    if any(failures.values()):
        return dict(result, status="invalid_outputs", first_token_mismatches=failures)
    result.update(savings(matrix, tier))
    for mode in ("cold", "gpu", tier):
        batches = [t[mode] for t in matrix]
        times = [row["ttft"] for batch in batches for row in batch["rows"]]
        result[mode] = dict(
            mean_ms=fmean(times),
            p95_ms=percentile(times, 0.95),
            requests_per_second=len(times) / sum(b["seconds"] for b in batches),
        )
    result[tier].update(
        gpu_load_bytes=fmean(
            t[tier]["counters"]["kv_offload_load_bytes"] for t in matrix
        ),
        gpu_seconds=fmean(t[tier]["io"]["gpu_seconds"] for t in matrix),
    )
    ratio = result["savings_ratio"]
    weight = None if ratio is None else min(1, max(0, ratio))
    broad = compare(groups["holdout"], tier, default, weight)
    result["holdout"] = broad
    if weight is None:
        result["reason"] = "unstable_gpu_savings"
        return result
    if scan:
        length, prefix, _ = cell
        result["credited_tokens"] = [
            credited(length, prefix, w) for w in (default, weight)
        ]
        if not groups["boundary"]:
            result["reason"] = "no_strict_split"
            return result
        targeted = compare(groups["boundary"], tier, default, weight)
        result["boundary"] = targeted
        if (
            targeted["strict_flips"] != len(groups["boundary"])
            or targeted["gain_ci95_ms"][0] <= 0
        ):
            result["reason"] = "boundary_inconclusive_or_worse"
            return result
    if broad["gain_ci95_ms"][0] <= 0 or broad["candidate"]["regret_ms"] > min(
        broad["no_credit"]["regret_ms"], broad["full_credit"]["regret_ms"]
    ):
        result["reason"] = "holdout_inconclusive_or_worse"
    else:
        result[key] = weight
        result["reason"] = "candidate_for_replay"
    return result


def validate_trial(profile, trial, plan, tier, check):
    phase, rep, length, prefix, size, rival = plan
    if trial["phase"] != phase or trial["round"] != rep:
        raise ValueError("unexpected phase or round")
    paths = trial["paths"]
    modes = {"cold", "gpu", tier}
    if phase == "smoke" and not profile.get("mount", {}).get("direct", True):
        modes.add("hot")
    if set(paths) != modes:
        raise ValueError("incomplete comparison")
    verified = True
    for mode, batch in paths.items():
        expected = dict(
            mode=tier if mode == "hot" else mode,
            length=length,
            prefix=rival if mode == "gpu" else prefix,
            concurrency=size,
            kv_bpt=profile["kv_bpt"],
            blocks_per_chunk=profile["blocks_per_chunk"],
        )
        if not expected.items() <= batch.items():
            raise ValueError("unexpected comparison shape")
        if not math.isfinite(batch["seconds"]) or batch["seconds"] <= 0:
            raise ValueError("invalid burst duration")
        verified &= check(batch, profile, mode)
    if phase == "smoke" and mismatches(paths):
        raise ValueError("first-token disagreement")
    return verified


def run(profile, tier, default, check, source, groups):
    """Share the stop conditions and adaptive schedule between capture and replay."""
    if not profile or not profile["cells"] or profile["repeats"] < 1:
        raise ValueError("empty run")
    if "schema" in profile and (
        profile["schema"] not in (SCHEMA, STRATIFIED) or profile["tier"] != tier
    ):
        raise ValueError("incompatible capture")
    # Random(-n) and Random(n) generate identical prompts.
    if profile.get("seed", 0) < 0:
        raise ValueError("start with a nonnegative seed")
    for entry in profile["cells"]:
        cell = tuple(entry)
        if cell in groups:
            raise ValueError("duplicate cell")
        groups[cell] = dict(matrix=[], holdout=[], boundary=[])
    if profile["num_cells"] != len(groups) or profile["vllm"].split("+")[0] != "0.35.0":
        raise ValueError("inconsistent run metadata")
    salts = set()
    prompt_sets = set()
    for seed, plan in enumerate(
        plans(profile, groups, tier, default), profile.get("seed", 0)
    ):
        trial = source(seed, plan)
        if trial is None or trial["seed"] != seed:
            raise ValueError("incomplete or duplicate rounds")
        if profile.get("schema") == STRATIFIED:
            digests = {b.get("prompt_digest") for b in trial["paths"].values()}
            if len(digests) != 1:
                raise ValueError("paths used different prompts")
            digest = digests.pop()
            if (
                not isinstance(digest, str)
                or len(digest) != 64
                or any(c not in "0123456789abcdef" for c in digest)
                or digest in prompt_sets
            ):
                raise ValueError("missing or repeated prompt digest")
            prompt_sets.add(digest)
        for batch in trial["paths"].values():
            if not batch["salt"] or batch["salt"] in salts:
                raise ValueError("reused cache namespace")
            salts.add(batch["salt"])
        verified = validate_trial(profile, trial, plan, tier, check)
        phase = plan[0]
        status = None
        if not verified:
            status = "functional_only"
        elif phase == "smoke" and profile["smoke_only"]:
            status = "smoke_passed"
        elif phase != "smoke":
            groups[plan[2:5]][phase].append(trial["paths"])
        yield trial, status
        if status:
            return


def summarize(
    records, tier, default, check, *, strict_tokens=False, enrich=None, aggregate=None
):
    records = iter(records)
    profile = next(records, None)
    groups = {}

    def read(seed, plan):
        return next(records, None)

    for trial, stop in run(profile, tier, default, check, read, groups):
        if stop:
            if next(records, None) is not None:
                raise ValueError("measurements after a stop condition")
            return {
                **profile,
                "status": stop,
                f"{tier}_credit": None,
                "stopped_at": trial["seed"],
            }
    if next(records, None) is not None:
        raise ValueError("unexpected trailing measurements")
    results = []
    for cell, phases in groups.items():
        row = cell_summary(cell, phases, tier, default, "schema" in profile)
        if row["status"] == "invalid_outputs":
            if strict_tokens:
                raise ValueError(f"first-token disagreement for {cell}")
        elif enrich:
            enrich(row, phases["matrix"])
        results.append(row)
    valid = all(r["status"] == "verified" for r in results)
    report = dict(
        **profile,
        status="measured" if valid else "partial",
        results=results,
        crossings=crossings(results, tier),
    )
    if aggregate:
        aggregate(report, groups)
    return report

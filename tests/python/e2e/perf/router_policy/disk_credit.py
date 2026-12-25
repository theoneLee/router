"""Calibrate filesystem KV reuse from an isolated vLLM 0.35.0 worker."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import tempfile
import time
from itertools import product
from pathlib import Path
from statistics import fmean

if __package__:
    from . import disk_io, host_credit as host
else:
    import disk_io
    import host_credit as host

MODES = ("cold", "gpu", "disk")


def check_disk(batch, mount):
    """Return whether every fs read was charged to its reader by Linux."""
    host.validate(batch, offload_mode="disk")
    stats = batch["io"]
    if any(
        stats[k]
        for k in ("promotion_failures", "allocation_failures", "write_failures")
    ):
        raise ValueError("offload job or promotion allocation failure")
    if not all(math.isfinite(v) and v >= 0 for v in stats.values()):
        raise ValueError("invalid I/O delta")
    reads = batch["reads"]
    if batch["mode"] != "disk":
        if reads or stats["fs_bytes"] or stats["promotion_seconds"]:
            raise ValueError("unexpected fs promotion on baseline")
        return True
    files = [f for read in reads for f in read["files"]]
    chunks = (
        batch["prefix"]
        * batch["concurrency"]
        // (host.BLOCK_SIZE * batch["blocks_per_chunk"])
    )
    if (
        len(set(files)) != chunks
        or sorted(files) != sorted(batch["stored"])
        or len(files) != chunks
    ):
        raise ValueError("loaded files differ from warmed chunks")
    expected = 0
    physical = (
        mount["filesystem"] not in ("tmpfs", "ramfs")
        and mount["probe_reads"][0] == mount["probe_size"]
        and (mount["direct"] or mount["probe_reads"][1] == 0)
    )
    for read in reads:
        if read["direct"] != mount["direct"] or read["stride"] <= 0:
            raise ValueError("unexpected I/O path or chunk size")
        nbytes = len(read["files"]) * read["stride"]
        expected += nbytes
        if not read["files"] or read["elapsed_ns"] <= 0:
            raise ValueError("empty filesystem read")
        physical &= read["read_bytes"] == nbytes
    if (
        stats["fs_bytes"] != expected
        or expected < batch["counters"]["kv_offload_load_bytes"]
    ):
        raise ValueError("fs promotion byte mismatch")
    if not all(
        stats[key] > 0 for key in ("fs_seconds", "promotion_seconds", "gpu_seconds")
    ):
        raise ValueError("missing transfer timing")
    return physical


def planned_cells(args):
    chunk = host.BLOCK_SIZE * args.blocks_per_chunk
    if min(chunk, args.repeats, *args.concurrency) < 1:
        raise ValueError("chunk size, repeats and concurrency must be positive")
    cells = []
    for length, pct, size in product(args.lengths, args.hit_percent, args.concurrency):
        prefix = min(length - 1, length * pct // 100) // chunk * chunk
        if not 0 < pct <= 100 or prefix < 2 * chunk:
            raise ValueError("choose at least two prefix chunks and leave a suffix")
        cell = (length, prefix, size)
        if cell in cells:
            raise ValueError("duplicate aligned cell")
        cells.append(cell)
    return cells


def drain(llm):
    """Finish asynchronous cascades and reset fences outside the timed call."""
    engine = llm.llm_engine
    connector = engine.engine_core.engine_core.scheduler.get_kv_connector()
    deadline = time.monotonic() + 30
    while connector.has_pending_push_work():
        if time.monotonic() >= deadline:
            raise RuntimeError("offload operations did not finish")
        engine.step()


def measure_path(
    llm, sampling, root, profile, prompts, mode, prefix, salt, *, hot=False
):
    from prometheus_client import REGISTRY

    host.reset(llm, True)
    drain(llm)
    inputs = [dict(p, cache_salt=salt) for p in prompts]
    warm = [
        dict(p, prompt_token_ids=p["prompt_token_ids"][:prefix] + [0]) for p in inputs
    ]
    with disk_io.observe_fs(root) as (writes, reads):
        if mode != "cold":
            llm.generate(warm, sampling, use_tqdm=False)
            drain(llm)
        if mode == "disk":
            # The tiering reset drains writes and clears CPU but preserves fs.
            host.reset(llm, True)
            drain(llm)
            disk_io.prepare(
                [root / f for f in writes], profile["mount"]["direct"], hot=hot
            )
        if reads:
            raise ValueError("unexpected read during warmup")
        stored = list(writes)
        before = host.snapshot(llm)
        previous = disk_io.snapshot(REGISTRY)
        start = time.perf_counter()
        outputs = llm.generate(inputs, sampling, use_tqdm=False)
        elapsed = time.perf_counter() - start
        drain(llm)
        after = host.snapshot(llm)
        current = disk_io.snapshot(REGISTRY)
        return dict(
            mode=mode,
            prefix=prefix,
            length=len(inputs[0]["prompt_token_ids"]),
            concurrency=len(inputs),
            kv_bpt=profile["kv_bpt"],
            blocks_per_chunk=profile["blocks_per_chunk"],
            salt=salt,
            rows=host.request_rows(outputs),
            seconds=elapsed,
            request_ids=[o.request_id for o in outputs],
            counters={k: after[k] - before[k] for k in before},
            io={k: current[k] - previous[k] for k in previous},
            stored=stored if mode == "disk" else [],
            reads=reads,
        )


def schedule(profile):
    # Holdouts use fresh requests, never the inputs used to fit the credit.
    length, prefix, _ = profile["cells"][0]
    yield ("smoke", 0, length, prefix, 1, prefix)
    chunk = host.BLOCK_SIZE * profile["blocks_per_chunk"]
    for phase in ("matrix", "holdout"):
        for rep in range(profile["repeats"]):
            for length, prefix, size in profile["cells"]:
                rival = prefix
                if phase == "holdout":
                    fraction = (0.25, 0.5, 0.75)[rep % 3]
                    rival = max(chunk, int(prefix * fraction) // chunk * chunk)
                yield (phase, rep + 1, length, prefix, size, rival)


def validate_trial(profile, trial, plan):
    phase, rep, length, prefix, size, rival = plan
    if trial["phase"] != phase or trial["round"] != rep:
        raise ValueError("unexpected phase or round")
    batches = trial["paths"]
    modes = set(MODES)
    if not profile["mount"]["direct"] and phase == "smoke":
        modes.add("hot")
    if set(batches) != modes:
        raise ValueError("incomplete comparison")
    physical = True
    for mode, batch in batches.items():
        expected = (
            "disk" if mode == "hot" else mode,
            length,
            rival if mode == "gpu" else prefix,
            size,
            profile["kv_bpt"],
            profile["blocks_per_chunk"],
        )
        if (
            tuple(
                batch[k]
                for k in (
                    "mode",
                    "length",
                    "prefix",
                    "concurrency",
                    "kv_bpt",
                    "blocks_per_chunk",
                )
            )
            != expected
        ):
            raise ValueError("unexpected comparison shape")
        if not math.isfinite(batch["seconds"]) or batch["seconds"] <= 0:
            raise ValueError("invalid burst duration")
        charged = check_disk(batch, profile["mount"])
        if mode == "disk":
            physical &= charged
        elif mode == "hot":
            physical &= all(read["read_bytes"] == 0 for read in batch["reads"])
    if phase == "smoke" and mismatches(batches):
        raise ValueError("first-token disagreement")
    return physical


def mismatches(batches):
    return sum(
        len({r["token"] for r in rows}) > 1
        for rows in zip(*(b["rows"] for b in batches.values()), strict=True)
    )


def measure(args):
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["VLLM_USE_SIMPLE_KV_OFFLOAD"] = "0"
    import vllm

    if vllm.__version__.split("+")[0] != "0.35.0":
        raise ValueError("fs instrumentation requires vLLM 0.35.0")
    with tempfile.TemporaryDirectory(dir=args.root) as directory:
        root = Path(directory).resolve()
        mount = disk_io.preflight(root)
        print(f"FS preflight: {mount}", flush=True)
        llm, sampling, profile = host.create_worker(
            args,
            spec_name="TieringOffloadingSpec",
            secondary_tiers=[
                dict(type="fs", root_dir=str(root), n_read_threads=2, n_write_threads=2)
            ],
        )
        config = llm.llm_engine.vllm_config
        profile.update(
            mount=mount,
            cells=args.cells,
            smoke_only=args.smoke_only,
            gpu_blocks=config.cache_config.num_gpu_blocks,
            cpu_budget_bytes=4 * 2**30,
            dtype="float16",
            block_size=host.BLOCK_SIZE,
        )
        # Initialize vLLM and lazy Prometheus metrics before the first timed path.
        llm.generate([{"prompt_token_ids": [1, 2, 3]}], sampling, use_tqdm=False)
        drain(llm)
        yield profile
        for seed, plan in enumerate(schedule(profile)):
            phase, rep, length, prefix, size, rival = plan
            rng = random.Random(seed)
            prompts = host.prompts_for(llm, rng, length, size)
            paths = {}
            modes = list(MODES)
            if not mount["direct"] and phase == "smoke":
                modes.append("hot")
            for mode in rng.sample(modes, len(modes)):
                paths[mode] = measure_path(
                    llm,
                    sampling,
                    root,
                    profile,
                    prompts,
                    "disk" if mode == "hot" else mode,
                    rival if mode == "gpu" else prefix,
                    f"disk-{seed}-{mode}",
                    hot=mode == "hot",
                )
            trial = dict(phase=phase, round=rep, seed=seed, paths=paths)
            yield trial
            if not validate_trial(profile, trial, plan) or (
                args.smoke_only and phase == "smoke"
            ):
                return


def percentile(values, p):
    return sorted(values)[math.ceil(len(values) * p) - 1]


def interval(samples):
    return [percentile(samples, 0.025), percentile(samples, 0.975)]


def savings(trials):
    """Resample bursts, never individual requests within a burst."""
    pairs = []
    for t in trials:
        cold, gpu, disk = (fmean(r["ttft"] for r in t[m]["rows"]) for m in MODES)
        pairs.append((cold - gpu, cold - disk))

    def means(rows):
        return tuple(map(fmean, zip(*rows)))

    gpu, disk = means(pairs)
    rng = random.Random(42)
    draws = [means(rng.choices(pairs, k=len(pairs))) for _ in range(1000)]
    gpu_ci = interval([g for g, _ in draws])
    stable = len(trials) >= 5 and gpu_ci[0] > 1
    return dict(
        gpu_saved_ms=gpu,
        disk_saved_ms=disk,
        gpu_saved_ci95=gpu_ci,
        disk_saved_ci95=interval([d for _, d in draws]),
        savings_ratio=disk / gpu if stable else None,
        ratio_ci95=interval([d / g for g, d in draws if g > 0]) if stable else None,
    )


def holdout(trials, weight):
    """Equal load, dense prefixes. Split ties equally in this offline estimate."""
    losses = []
    decisions = 0
    for t in trials:
        gpu, disk = t["gpu"], t["disk"]
        cost = math.ceil(disk["length"] - weight * disk["prefix"])
        other = gpu["length"] - gpu["prefix"]
        share = 1.0 if cost < other else 0.5 if cost == other else 0.0
        decisions += share
        delta = fmean(r["ttft"] for r in disk["rows"]) - fmean(
            r["ttft"] for r in gpu["rows"]
        )
        losses.append(share * max(delta, 0) + (1 - share) * max(-delta, 0))
    return dict(
        weight=weight, disk_share=decisions / len(trials), regret_ms=fmean(losses)
    )


def cell_summary(cell, matrix, test):
    # An output mismatch invalidates the entire setting. Never select just
    # the faster matching subset or fit a weight to a failed comparison.
    failures = {
        phase: sum(mismatches(t) for t in trials)
        for phase, trials in (("matrix", matrix), ("holdout", test))
    }
    if any(failures.values()):
        return dict(
            cell=cell,
            rounds=len(matrix),
            first_token_mismatches=failures,
            status="invalid_outputs",
            disk_credit=None,
        )
    result = savings(matrix)
    result.update(cell=cell, rounds=len(matrix), status="verified")
    for mode in MODES:
        batches = [t[mode] for t in matrix]
        latency = [row["ttft"] for batch in batches for row in batch["rows"]]
        result[mode] = dict(
            mean_ms=fmean(latency),
            p95_ms=percentile(latency, 0.95),
            requests_per_second=len(latency) / sum(b["seconds"] for b in batches),
        )
    result["disk"].update(
        {
            key: fmean(t["disk"]["io"][key] for t in matrix)
            for key in ("fs_bytes", "fs_seconds", "promotion_seconds", "gpu_seconds")
        }
    )
    result["disk"]["storage_read_bytes"] = fmean(
        sum(r["read_bytes"] for r in t["disk"]["reads"]) for t in matrix
    )
    result["disk"]["gpu_load_bytes"] = fmean(
        t["disk"]["counters"]["kv_offload_load_bytes"] for t in matrix
    )
    result["default"] = holdout(test, 0.3)
    result["no_credit"] = holdout(test, 0)
    result["full_credit"] = holdout(test, 1)
    result["disk_credit"] = None
    if result["savings_ratio"] is not None:
        candidate = holdout(test, min(1, max(0, result["savings_ratio"])))
        result["candidate"] = candidate
        gains = [
            holdout([trial], 0.3)["regret_ms"]
            - holdout([trial], candidate["weight"])["regret_ms"]
            for trial in test
        ]
        rng = random.Random(73)
        ci = interval([fmean(rng.choices(gains, k=len(gains))) for _ in range(1000)])
        result["holdout_gain_ci95_ms"] = ci
        if ci[0] > 0 and candidate["regret_ms"] <= min(
            result["no_credit"]["regret_ms"], result["full_credit"]["regret_ms"]
        ):
            result["disk_credit"] = candidate["weight"]
    return result


def summarize(records):
    records = iter(records)
    profile = next(records, None)
    if not profile or not profile["cells"] or profile["repeats"] < 1:
        raise ValueError("empty run")
    cells = {tuple(cell): {"matrix": [], "holdout": []} for cell in profile["cells"]}
    if len(cells) != len(profile["cells"]):
        raise ValueError("duplicate cell")
    if profile["num_cells"] != len(cells) or profile["vllm"].split("+")[0] != "0.35.0":
        raise ValueError("inconsistent run metadata")
    salts = set()
    for seed, plan in enumerate(schedule(profile)):
        trial = next(records, None)
        if trial is None or trial["seed"] != seed:
            raise ValueError("incomplete or duplicate rounds")
        for batch in trial["paths"].values():
            if not batch["salt"] or batch["salt"] in salts:
                raise ValueError("reused cache namespace")
            salts.add(batch["salt"])
        physical = validate_trial(profile, trial, plan)
        phase = plan[0]
        if not physical or (phase == "smoke" and profile["smoke_only"]):
            if next(records, None) is not None:
                raise ValueError("measurements after a stop condition")
            return dict(
                **profile,
                status="smoke_passed" if physical else "functional_only",
                disk_credit=None,
                stopped_at=seed,
            )
        if phase != "smoke":
            cells[plan[2:5]][phase].append(trial["paths"])
    if next(records, None) is not None:
        raise ValueError("unexpected trailing measurements")
    results = [
        cell_summary(key, groups["matrix"], groups["holdout"])
        for key, groups in cells.items()
    ]
    valid = all(r["status"] == "verified" for r in results)
    return dict(**profile, status="measured" if valid else "partial", results=results)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    run = commands.add_parser("measure")
    run.add_argument("path", type=Path)
    run.add_argument("--root", type=Path, required=True)
    run.add_argument("--model", required=True)
    run.add_argument("--revision", required=True)
    run.add_argument("--lengths", nargs="+", type=int, default=[512, 2048])
    run.add_argument("--hit-percent", nargs="+", type=int, default=[50])
    run.add_argument("--concurrency", nargs="+", type=int, default=[1])
    run.add_argument("--repeats", type=int, default=6)
    run.add_argument("--blocks-per-chunk", type=int, default=1)
    run.add_argument("--smoke-only", action="store_true")
    commands.add_parser("summarize").add_argument("path", type=Path)
    args = cli.parse_args()
    try:
        if args.command == "measure":
            args.cells = planned_cells(args)
            with args.path.open("x", encoding="utf-8") as f:
                for record in measure(args):
                    print(json.dumps(record, allow_nan=False), file=f, flush=True)
        with args.path.open(encoding="utf-8") as f:
            summary = summarize(map(json.loads, f))
        print(json.dumps(summary, indent=2, allow_nan=False))
    except (KeyError, ValueError, OSError, TypeError) as exc:
        cli.error(f"{args.path}: {exc}")


if __name__ == "__main__":
    main()

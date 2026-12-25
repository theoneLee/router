"""Calibrate filesystem KV reuse from an isolated vLLM 0.35.0 worker."""

from __future__ import annotations

import argparse
import json
import math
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

cal = host.cal
schedule = cal.schedule
MODES = ("cold", "gpu", "disk")
DEFAULT = 0.3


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
        previous = disk_io.snapshot(REGISTRY)
        batch = host.timed_burst(llm, sampling, profile, inputs, mode, prefix, salt)
        drain(llm)
        current = disk_io.snapshot(REGISTRY)
        # The directory belongs to this run. Keep only evidence once stores
        # have drained so scratch space is bounded by a single path.
        for name in set(writes):
            (root / name).unlink()
        return dict(
            batch,
            io={k: current[k] - previous[k] for k in previous},
            stored=stored if mode == "disk" else [],
            reads=reads,
        )


def check_path(batch, profile, mode):
    charged = check_disk(batch, profile["mount"])
    if mode == "hot":
        return all(read["read_bytes"] == 0 for read in batch["reads"])
    return charged


def measure(args):
    host.scan_worker()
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
        profile["mount"] = mount
        llm.generate([{"prompt_token_ids": [1, 2, 3]}], sampling, use_tqdm=False)
        drain(llm)

        def path(prompts, mode, prefix, salt):
            return measure_path(
                llm,
                sampling,
                root,
                profile,
                prompts,
                "disk" if mode == "hot" else mode,
                prefix,
                salt,
                hot=mode == "hot",
            )

        yield from host.capture(args, llm, profile, "disk", DEFAULT, check_path, path)


def disk_metrics(result, matrix):
    result["disk"].update(
        {
            key: fmean(t["disk"]["io"][key] for t in matrix)
            for key in ("fs_bytes", "fs_seconds", "promotion_seconds", "gpu_seconds")
        }
    )
    result["disk"]["storage_read_bytes"] = fmean(
        sum(r["read_bytes"] for r in t["disk"]["reads"]) for t in matrix
    )
    # Preserve the keys returned by the original disk reader.
    broad = result["holdout"]
    for key in ("default", "no_credit", "full_credit", "candidate"):
        if key in broad:
            result[key] = broad[key]
    if "gain_ci95_ms" in broad:
        result["holdout_gain_ci95_ms"] = broad["gain_ci95_ms"]


def summarize(records):
    return host.operator.summarize(
        records, "disk", DEFAULT, check_path, enrich=disk_metrics
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    host.scan_options(commands).add_argument("--root", type=Path, required=True)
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
        if args.command == "scan":
            return host.operator.execute(args, measure, summarize)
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

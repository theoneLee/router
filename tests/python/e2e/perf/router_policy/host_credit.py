"""Measure worker-local host KV reuse or summarize a saved JSONL run on CPU."""

from __future__ import annotations

import argparse
import hashlib
import platform
import json
import math
import os
import random
import time
from collections import defaultdict
from itertools import chain, product
from pathlib import Path
from statistics import fmean

if __package__:
    from . import tier_calibration as cal, tier_profile as operator
else:
    import tier_calibration as cal
    import tier_profile as operator

BLOCK_SIZE = cal.BLOCK_SIZE
DEFAULT = 0.8
MODES = ("cold", "gpu", "cpu")
COUNTERS = ("prefix_cache_hits", "external_prefix_cache_hits", "kv_offload_load_bytes")


def validate(batch, *, offload_mode="cpu"):
    """Prove a homogeneous burst's cache origin before using any of its times."""
    mode = batch["mode"]
    length, prefix = batch["length"], batch["prefix"]
    size, bpt = batch["concurrency"], batch["kv_bpt"]
    rows = batch["rows"]
    if mode not in ("cold", "gpu", offload_mode) or batch.get("invalid"):
        raise ValueError(f"invalid {mode} batch: {batch.get('invalid')}")
    chunk = (
        BLOCK_SIZE if mode == "gpu" else BLOCK_SIZE * batch.get("blocks_per_chunk", 1)
    )
    if not 0 < prefix < length or chunk <= 0 or prefix % chunk or bpt <= 0:
        raise ValueError("invalid prefix or KV layout")
    if not rows or len(rows) != size:
        raise ValueError("incomplete burst")

    # Every request has the same prefix length. Zero hits in the other tier
    # and the per-request cached totals exclude a mixture of cache sources.
    gpu = prefix if mode == "gpu" else 0
    cpu = prefix if mode == offload_mode else 0
    expected = (gpu * size, cpu * size, cpu * size * bpt)
    for key, target in zip(COUNTERS, expected):
        observed = batch["counters"].get(key)
        if observed != target:
            raise ValueError(f"{mode} {key}: expected {target}, got {observed}")
    # Some recorders also expose per-request prefill source statistics.
    source = {"gpu": gpu, "host": cpu, "computed": length - gpu - cpu}
    for row in rows:
        if row["cached"] != gpu + cpu or row["preemptions"]:
            raise ValueError(f"{mode} cached token mismatch or preemption")
        if source.keys() & row.keys() and not source.items() <= row.items():
            raise ValueError(f"{mode} prefill source mismatch")
        if type(row["token"]) is not int or row["token"] < 0:
            raise ValueError("missing or invalid first token")
        if not math.isfinite(row["ttft"]) or row["ttft"] <= 0:
            raise ValueError("invalid first-token latency")


def summarize(batches, *, strict_tokens=False):
    """Pair identical inputs, then compute a ratio of mean time savings."""
    batches = iter(batches)
    first = next(batches, None)
    if first is None:
        raise ValueError("expected one nonempty worker configuration per file")
    batches = chain([first], batches)
    if "schema" in first:
        return operator.summarize(
            batches, "cpu", DEFAULT, check_host, strict_tokens=strict_tokens
        )
    cells = defaultdict(lambda: defaultdict(dict))
    profile = None
    for batch in batches:
        if batch["phase"] in ("warmup", "smoke"):
            continue
        if batch["phase"] != "matrix":
            raise ValueError(f"unknown phase: {batch['phase']}")
        validate(batch)
        current = {key: batch[key] for key in ("model", "hardware", "kv_bpt")}
        for key in ("revision", "vllm", "blocks_per_chunk", "repeats", "num_cells"):
            current[key] = batch.get(key)
        if profile is None:
            profile = current
        elif current != profile:
            raise ValueError("mixed worker configurations")
        cell = batch["length"], batch["prefix"], batch["concurrency"]
        seed, mode = batch["seed"], batch["mode"]
        trial = cells[cell][seed]
        if mode in trial:
            raise ValueError(f"duplicate {mode} for {cell}, seed {seed}")
        trial[mode] = batch["rows"]
    if profile is None:
        raise ValueError("expected one nonempty worker configuration per file")
    if profile["num_cells"] is not None and len(cells) != profile["num_cells"]:
        raise ValueError("incomplete measurement grid")

    results = []
    for (length, prefix, concurrency), trials in sorted(cells.items()):
        times = defaultdict(list)
        mismatches = 0
        for seed, trial in trials.items():
            if trial.keys() != set(MODES):
                raise ValueError(f"incomplete triplet for seed {seed}")
            for mode, rows in trial.items():
                times[mode].append(fmean(row["ttft"] for row in rows))
            for requests in zip(*(trial[m] for m in MODES)):
                if len({r["token"] for r in requests}) != 1:
                    if strict_tokens:
                        raise ValueError(f"first-token disagreement for seed {seed}")
                    mismatches += 1
        if profile["repeats"] is not None and set(trials) != set(
            range(1, profile["repeats"] + 1)
        ):
            raise ValueError(f"incomplete rounds for {(length, prefix, concurrency)}")
        cold, gpu, cpu = (fmean(times[m]) for m in MODES)
        results.append(
            dict(
                length=length,
                prefix=prefix,
                concurrency=concurrency,
                rounds=len(trials),
                host_load_bytes_per_burst=prefix * concurrency * profile["kv_bpt"],
                cold_ms=cold,
                gpu_ms=gpu,
                cpu_ms=cpu,
                host_saved_ms=cold - cpu,
                gpu_saved_ms=cold - gpu,
                host_minus_gpu_ms=cpu - gpu,
                savings_ratio=(cold - cpu) / (cold - gpu) if cold > gpu else None,
                first_token_mismatches=mismatches,
            )
        )
    return {**profile, "results": results}


def snapshot(llm):
    totals = dict.fromkeys(COUNTERS, 0)
    for metric in llm.get_metrics():
        name = metric.name.removeprefix("vllm:")
        if name in totals:
            totals[name] += metric.value
    return totals


def prompts_for(llm, rng, length, concurrency):
    vocab = llm.llm_engine.vllm_config.model_config.get_vocab_size()
    # Reserve zero as a sentinel so warming never extends the desired prefix.
    return [
        {"prompt_token_ids": rng.choices(range(1, vocab), k=length)}
        for _ in range(concurrency)
    ]


def reset(llm, all_tiers):
    # A completed generation can still have asynchronous stores in flight.
    for _ in range(60):
        if llm.reset_prefix_cache(reset_connector=all_tiers):
            return
        time.sleep(0.05)
    raise RuntimeError("prefix cache reset failed")


def request_rows(outputs):
    return [
        dict(
            cached=o.num_cached_tokens,
            preemptions=o.metrics.num_preemptions,
            ttft=o.metrics.first_token_latency * 1000,
            token=o.outputs[0].token_ids[0],
        )
        for o in outputs
    ]


def measure_trial(llm, sampling, profile, length, prefix, concurrency, seed):
    rng = random.Random(seed)
    prompts = prompts_for(llm, rng, length, concurrency)
    warm = [{"prompt_token_ids": p["prompt_token_ids"][:prefix] + [0]} for p in prompts]

    for mode in rng.sample(MODES, len(MODES)):
        reset(llm, True)
        if mode != "cold":
            llm.generate(warm, sampling, use_tqdm=False)
            if mode == "cpu":
                reset(llm, False)
        before = snapshot(llm)
        outputs = llm.generate(prompts, sampling, use_tqdm=False)
        after = snapshot(llm)
        rows = request_rows(outputs)
        batch = dict(
            **profile,
            seed=seed,
            mode=mode,
            length=length,
            prefix=prefix,
            concurrency=concurrency,
            rows=rows,
            counters={k: after[k] - before[k] for k in COUNTERS},
        )
        validate(batch)
        yield batch


def create_worker(args, **connector_options):
    # Keep vLLM, CUDA and downloads out of the offline path and test collection.
    os.environ["VLLM_USE_SIMPLE_KV_OFFLOAD"] = "0"
    import torch
    import vllm

    if torch.cuda.device_count() != 1:
        raise ValueError("select one GPU with CUDA_VISIBLE_DEVICES")
    deployment = getattr(args, "deployment", None)
    options = (
        operator.engine_args(deployment)
        if deployment
        else dict(
            model=args.model,
            revision=args.revision,
            dtype="float16",
            max_model_len=max(args.lengths) + 1,
            max_num_seqs=max(args.concurrency),
            max_num_batched_tokens=4096,
            enable_chunked_prefill=True,
            enable_prefix_caching=True,
            block_size=BLOCK_SIZE,
            kv_offloading_size=4,
            kv_offloading_backend="native",
            kv_cache_memory_bytes=4 * 2**30,
            enforce_eager=True,
        )
    )
    external = deployment and deployment["offloading"]["backend"] == "mooncake"
    connector = "MooncakeStoreConnector" if external else "OffloadingConnector"
    llm = vllm.LLM(
        **options,
        kv_transfer_config={
            "kv_connector": connector,
            "kv_role": "kv_both",
            "kv_connector_extra_config": {}
            if external
            else {
                "blocks_per_chunk": args.blocks_per_chunk,
                **connector_options,
            },
        },
        skip_tokenizer_init=True,
        disable_log_stats=False,
    )
    config = llm.llm_engine.vllm_config
    if config.kv_transfer_config.kv_connector != connector:
        raise ValueError(f"expected {connector}")
    model = config.model_config
    parallel = config.parallel_config
    # Dense full attention, FP16, single rank. Two tensors (K, V), two bytes each.
    bpt = (
        4
        * model.get_num_layers(parallel)
        * model.get_num_kv_heads(parallel)
        * model.get_head_size()
    )
    profile = dict(
        model=args.model,
        revision=args.revision,
        hardware=torch.cuda.get_device_name(),
        vllm=vllm.__version__,
        kv_bpt=bpt,
        blocks_per_chunk=args.blocks_per_chunk,
        repeats=args.repeats,
        num_cells=len(args.cells),
    )
    if deployment:
        from vllm.distributed.kv_transfer.kv_transfer_state import get_kv_transfer_group

        spec = connector if external else get_kv_transfer_group().connector_worker.spec
        tier = (
            "external"
            if external
            else "disk"
            if "secondary_tiers" in connector_options
            else "cpu"
        )
        profile["environment"] = dict(
            python=platform.python_version(),
            os=platform.platform(),
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
            gpu_bytes=torch.cuda.get_device_properties(0).total_memory,
            worker="in_process",
            metrics="engine_and_prometheus_registry",
        )
        profile["deployment"] = deployment
        profile["effective"] = operator.readback(
            config, spec, deployment, args.cells, tier
        )
        print("Effective settings", json.dumps(profile["effective"]), flush=True)
    sampling = vllm.SamplingParams(
        temperature=0, max_tokens=1, ignore_eos=True, detokenize=False
    )
    return llm, sampling, profile


def measure(args):
    llm, sampling, profile = create_worker(args)
    for rep in range(args.repeats + 1):
        for length, prefix, size in args.cells:
            for batch in measure_trial(
                llm, sampling, profile, length, prefix, size, rep
            ):
                yield dict(batch, phase="warmup" if rep == 0 else "matrix")


def check_host(batch, profile, mode):
    validate(batch)
    seconds = batch["io"]["gpu_seconds"]
    if not math.isfinite(seconds) or seconds < 0 or (seconds > 0) != (mode == "cpu"):
        raise ValueError("invalid CPU load time")
    return True


def load_seconds():
    # get_metrics() truncates fractional counter values in vLLM 0.35.
    from prometheus_client import REGISTRY

    return sum(
        s.value
        for f in REGISTRY.collect()
        if f.name == "vllm:kv_offload_load_time"
        for s in f.samples
        if s.name == f.name + "_total"
    )


def measure_host(llm, sampling, profile, prompts, mode, prefix, salt):
    reset(llm, True)
    inputs = [dict(p, cache_salt=salt) for p in prompts]
    if mode != "cold":
        warm = [
            dict(p, prompt_token_ids=p["prompt_token_ids"][:prefix] + [0])
            for p in inputs
        ]
        llm.generate(warm, sampling, use_tqdm=False)
        if mode == "cpu":
            reset(llm, False)
    previous = load_seconds()
    batch = timed_burst(llm, sampling, profile, inputs, mode, prefix, salt)
    return dict(batch, io=dict(gpu_seconds=load_seconds() - previous))


def timed_burst(llm, sampling, profile, inputs, mode, prefix, salt):
    prompts = [p["prompt_token_ids"] for p in inputs]
    digest = hashlib.sha256(
        json.dumps(prompts, separators=(",", ":")).encode()
    ).hexdigest()
    before = snapshot(llm)
    start = time.perf_counter()
    outputs = llm.generate(inputs, sampling, use_tqdm=False)
    elapsed = time.perf_counter() - start
    after = snapshot(llm)
    return dict(
        mode=mode,
        prefix=prefix,
        length=len(inputs[0]["prompt_token_ids"]),
        prompt_digest=digest,
        concurrency=len(inputs),
        kv_bpt=profile["kv_bpt"],
        blocks_per_chunk=profile["blocks_per_chunk"],
        salt=salt,
        rows=request_rows(outputs),
        seconds=elapsed,
        request_ids=[o.request_id for o in outputs],
        counters={k: after[k] - before[k] for k in before},
    )


def scan_worker():
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["VLLM_USE_SIMPLE_KV_OFFLOAD"] = "0"
    import vllm

    if vllm.__version__.split("+")[0] != "0.35.0":
        raise ValueError("scan instrumentation requires vLLM 0.35.0")


def capture(args, llm, profile, tier, default, check, path):
    profile.update(
        schema=cal.STRATIFIED if "deployment" in profile else cal.SCHEMA,
        tier=tier,
        seed=getattr(args, "seed", 0),
        cells=args.cells,
        smoke_only=args.smoke_only,
        gpu_blocks=llm.llm_engine.vllm_config.cache_config.num_gpu_blocks,
        cpu_budget_bytes=profile["effective"]["offloading"].get("cpu_kv_bytes", 0)
        if "deployment" in profile
        else 4 * 2**30,
        dtype="float16",
        block_size=BLOCK_SIZE,
    )
    if "deployment" in profile:
        default = operator.check_capture(profile, tier)
    yield profile

    def collect(seed, plan):
        phase, rep, length, prefix, size, rival = plan
        rng = random.Random(seed)
        prompts = prompts_for(llm, rng, length, size)
        modes = ["cold", "gpu", tier]
        if phase == "smoke" and not profile.get("mount", {}).get("direct", True):
            modes.append("hot")
        paths = {}
        for mode in rng.sample(modes, len(modes)):
            paths[mode] = path(
                prompts,
                mode,
                rival if mode == "gpu" else prefix,
                f"{profile.get('namespace', '')}{tier}-{seed}-{mode}",
            )
        return dict(phase=phase, round=rep, seed=seed, paths=paths)

    for trial, _ in cal.run(profile, tier, default, check, collect, {}):
        yield trial


def scan(args):
    scan_worker()
    llm, sampling, profile = create_worker(args)
    llm.generate([{"prompt_token_ids": [1, 2, 3]}], sampling, use_tqdm=False)

    def path(prompts, mode, prefix, salt):
        return measure_host(llm, sampling, profile, prompts, mode, prefix, salt)

    yield from capture(args, llm, profile, "cpu", DEFAULT, check_host, path)


def scan_options(commands):
    run = commands.add_parser(
        "scan", help="calibrate fixed-length inputs and test decision boundaries"
    )
    run.add_argument("path", type=Path)
    run.add_argument("--profile", type=Path, help="versioned deployment JSON")
    run.add_argument("--export", type=Path, help="write a portable calibration report")
    run.add_argument(
        "--preflight",
        action="store_true",
        help="validate a profile and print the plan on CPU",
    )
    run.add_argument("--model")
    run.add_argument("--revision")
    run.add_argument("--lengths", type=int, nargs="+")
    run.add_argument("--prefix-tokens", type=int, nargs="+")
    run.add_argument("--concurrency", type=int, nargs="+")
    run.add_argument("--blocks-per-chunk", type=int)
    run.add_argument("--repeats", type=int)
    run.add_argument("--seed", type=int)
    run.add_argument("--smoke-only", action="store_true")
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    scan_options(commands)
    run = commands.add_parser("measure", help="run an isolated dense FP16 worker")
    run.add_argument("path", type=Path)
    run.add_argument("--model", required=True)
    run.add_argument("--revision", required=True)
    run.add_argument("--lengths", type=int, nargs="+", default=[512, 2048])
    run.add_argument("--hit-percent", type=int, nargs="+", default=[50])
    run.add_argument("--concurrency", type=int, nargs="+", default=[1])
    run.add_argument("--blocks-per-chunk", type=int, default=1)
    run.add_argument("--repeats", type=int, default=5)
    read = commands.add_parser("summarize", help="validate a saved run without vLLM")
    read.add_argument("path", type=Path)
    read.add_argument("--strict-tokens", action="store_true")
    args = parser.parse_args()
    try:
        if args.command == "scan":
            return operator.execute(args, scan, summarize)
        elif args.command == "measure":
            chunk = BLOCK_SIZE * args.blocks_per_chunk
            if min(chunk, args.repeats, *args.concurrency) <= 0:
                parser.error("chunk size, repeats and concurrency must be positive")
            args.cells = []
            for length, pct, size in product(
                args.lengths, args.hit_percent, args.concurrency
            ):
                prefix = min(length - 1, length * pct // 100) // chunk * chunk
                if not 0 < pct <= 100 or not 0 < prefix < length:
                    parser.error(
                        "each prefix must contain a full chunk and leave a suffix"
                    )
                if (length, prefix, size) in args.cells:
                    parser.error("duplicate case after chunk alignment")
                args.cells.append((length, prefix, size))
            with args.path.open("x", encoding="utf-8") as out:
                for batch in measure(args):
                    print(json.dumps(batch), file=out, flush=True)
        with args.path.open(encoding="utf-8") as src:
            result = summarize(
                map(json.loads, src),
                strict_tokens=getattr(args, "strict_tokens", False),
            )
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(f"{args.path}: {error}")


if __name__ == "__main__":
    main()

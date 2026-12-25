"""Versioned inputs and operator reports for the isolated tier probes."""

from __future__ import annotations

import json
from argparse import Namespace
from itertools import chain
from pathlib import Path

if __package__:
    from . import tier_calibration as cal
else:
    import tier_calibration as cal

SCHEMA = "tier-calibration-v1"
FIXED = dict(
    dtype="float16",
    tensor_parallel_size=1,
    block_size=cal.BLOCK_SIZE,
    enable_prefix_caching=True,
    enable_chunked_prefill=True,
    enforce_eager=True,
)
LIMITS = (
    "max_model_len",
    "max_num_seqs",
    "max_num_batched_tokens",
    "kv_cache_memory_bytes",
)
FLAGS = {"cpu": "host", "disk": "disk"}
SPECS = {"cpu": "CPUOffloadingSpec", "disk": "TieringOffloadingSpec"}


def fields(data, required, optional=()):
    if not isinstance(data, dict):
        raise ValueError("expected a JSON object")
    missing = set(required) - data.keys()
    extra = data.keys() - set(required) - set(optional)
    if missing or extra:
        raise ValueError(
            f"missing fields {sorted(missing)}, unsupported fields {sorted(extra)}"
        )


def positive(key, value):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{key} must be a positive integer")


def plan(data):
    """Validate a deployment without importing CUDA or opening any output."""
    fields(data, ("schema", "engine", "offloading", "workload", "router"))
    if data["schema"] != SCHEMA:
        raise ValueError(f"expected {SCHEMA}")
    engine, off, load = data["engine"], data["offloading"], data["workload"]
    fields(engine, (*FIXED, *LIMITS, "model", "revision"))
    fields(off, ("cpu_kv_bytes", "blocks_per_chunk", "backend"))
    fields(
        load, ("input_lengths", "concurrency", "repeats", "seed"), ("prefix_tokens",)
    )
    fields(data["router"], ("host_credit", "disk_credit"))
    for key, expected in FIXED.items():
        if type(engine[key]) is not type(expected) or engine[key] != expected:
            raise ValueError(f"unsupported {key}, expected {expected}")
    for key in ("model", "revision"):
        if not isinstance(engine[key], str) or not engine[key].strip():
            raise ValueError(f"provide a nonempty {key}")
    for key in LIMITS:
        positive(key, engine[key])
    if off["backend"] != "native":
        raise ValueError("only the native offloading backend is supported")
    for key in ("blocks_per_chunk", "cpu_kv_bytes"):
        positive(key, off[key])
    for key, value in data["router"].items():
        if type(value) not in (int, float) or not 0 <= value <= 1:
            raise ValueError(f"{key} must be in [0, 1]")
    positive("repeats", load["repeats"])
    if type(load["seed"]) is not int or load["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer")
    for key in ("input_lengths", "concurrency", "prefix_tokens"):
        if key not in load:
            continue
        if not isinstance(load[key], list) or not load[key]:
            raise ValueError(f"{key} must be a nonempty array")
        for value in load[key]:
            positive(key, value)
    if max(load["input_lengths"]) + 1 > engine["max_model_len"]:
        raise ValueError("max_model_len must leave space for one output token")
    if max(load["concurrency"]) > engine["max_num_seqs"]:
        raise ValueError("concurrency exceeds max_num_seqs")
    if engine["max_num_batched_tokens"] < engine["max_num_seqs"]:
        raise ValueError("max_num_batched_tokens must cover max_num_seqs")

    chunk = cal.BLOCK_SIZE * off["blocks_per_chunk"]
    cells = []
    for length in load["input_lengths"]:
        # Use the same ladder for all loads at this length. Round down to chunks.
        ladder = sorted(
            {length // d // chunk * chunk for d in (32, 16, 8, 4, 2)}
            | {3 * length // 4 // chunk * chunk}
        )
        prefixes = load.get("prefix_tokens", [p for p in ladder if p >= 2 * chunk])
        if not prefixes:
            raise ValueError(
                f"input {length} needs two chunks of {chunk} tokens and a suffix"
            )
        cells.extend(
            cal.scan_cells(
                Namespace(
                    lengths=[length],
                    prefix_tokens=prefixes,
                    blocks_per_chunk=off["blocks_per_chunk"],
                    **{k: load[k] for k in ("concurrency", "seed", "repeats")},
                )
            )
        )
    if len(cells) != len(set(cells)):
        raise ValueError("duplicate cell")
    return sorted(cells)


def engine_args(data):
    off = data["offloading"]
    return dict(
        **data["engine"],
        kv_offloading_size=off["cpu_kv_bytes"] / 2**30,
        kv_offloading_backend=off["backend"],
    )


def readback(config, spec, deployment, cells, tier):
    """Read the instantiated scheduler, cache and worker offload spec."""
    model, sched = config.model_config, config.scheduler_config
    cache = config.cache_config
    if (
        model.is_hybrid
        or model.use_mla
        or model.quantization is not None
        or model.get_sliding_window()
        or cache.cache_dtype not in ("auto", "float16")
    ):
        raise ValueError("expected dense full attention with FP16 KV")
    expected_spec = SPECS[tier]
    if type(spec).__name__ != expected_spec:
        raise ValueError(f"expected {expected_spec}")
    engine = dict(
        model=model.model,
        revision=model.revision,
        dtype=str(model.dtype).removeprefix("torch."),
        tensor_parallel_size=config.parallel_config.tensor_parallel_size,
        max_model_len=model.max_model_len,
        enforce_eager=model.enforce_eager,
        block_size=cache.block_size,
        kv_cache_memory_bytes=cache.kv_cache_memory_bytes,
        enable_prefix_caching=cache.enable_prefix_caching,
        max_num_seqs=sched.max_num_seqs,
        max_num_batched_tokens=sched.max_num_batched_tokens,
        enable_chunked_prefill=sched.enable_chunked_prefill,
    )
    off = dict(
        backend=cache.kv_offloading_backend,
        cpu_kv_bytes=int(spec.extra_config["cpu_bytes_to_use"]),
        blocks_per_chunk=spec.blocks_per_chunk,
    )
    for section, actual in (("engine", engine), ("offloading", off)):
        for key, value in actual.items():
            if deployment[section][key] != value:
                raise ValueError(
                    f"effective {section}.{key}={value} differs from profile"
                )
    gpu_blocks = cache.num_gpu_blocks
    if any(
        ((n + cal.BLOCK_SIZE - 1) // cal.BLOCK_SIZE) * c >= gpu_blocks
        for n, _, c in cells
    ):
        raise ValueError("burst exceeds effective GPU block capacity")
    if any(
        p * c > spec.num_chunks * spec.blocks_per_chunk * cal.BLOCK_SIZE
        for _, p, c in cells
    ):
        raise ValueError("prefix burst exceeds CPU chunk capacity")
    return dict(
        engine=engine,
        offloading=off,
        spec=expected_spec,
        gpu_blocks=gpu_blocks,
        cpu_chunks=spec.num_chunks,
        cpu_chunk_bytes=spec.kv_bytes_per_chunk,
    )


def configure(args):
    """Keep the original flag-based interface for old commands."""
    if args.profile is None:
        if args.preflight or not args.model or not args.revision:
            raise ValueError(
                "supply --profile for preflight or --model and --revision for legacy scans"
            )
        for key, value in dict(
            lengths=[2048],
            prefix_tokens=[64, 128, 256, 512, 1024, 1536],
            concurrency=[1],
            blocks_per_chunk=1,
            repeats=6,
            seed=8120000,
        ).items():
            if getattr(args, key) is None:
                setattr(args, key, value)
        args.cells = cal.scan_cells(args)
        return
    if any(
        getattr(args, k) is not None
        for k in (
            "model",
            "revision",
            "lengths",
            "prefix_tokens",
            "concurrency",
            "blocks_per_chunk",
            "repeats",
            "seed",
        )
    ):
        raise ValueError("do not mix profile and engine/workload flags")
    data = json.loads(args.profile.read_text(encoding="utf-8"))
    args.cells = plan(data)
    args.deployment = data
    args.model = data["engine"]["model"]
    args.revision = data["engine"]["revision"]
    args.blocks_per_chunk = data["offloading"]["blocks_per_chunk"]
    args.seed = data["workload"]["seed"]
    args.repeats = data["workload"]["repeats"]


def check_capture(profile, tier):
    """Verify the persisted plan before regenerating any adaptive trials."""
    data = profile["deployment"]
    load = data["workload"]
    actual = profile["effective"]
    if (
        plan(data) != [tuple(cell) for cell in profile["cells"]]
        or any(actual[k] != data[k] for k in ("engine", "offloading"))
        or any(
            profile[k] != data["engine"][k]
            for k in ("model", "revision", "block_size", "dtype")
        )
        or actual["spec"] != SPECS[tier]
        or actual["gpu_blocks"] != profile["gpu_blocks"]
        or data["offloading"]["cpu_kv_bytes"] != profile["cpu_budget_bytes"]
        or data["offloading"]["blocks_per_chunk"] != profile["blocks_per_chunk"]
        or load["seed"] != profile["seed"]
        or load["repeats"] != profile["repeats"]
    ):
        raise ValueError("capture differs from deployment")
    return data["router"][FLAGS[tier] + "_credit"]


def summarize(records, tier, default, check, **kwargs):
    records = iter(records)
    header = next(records, None)
    records = chain([header], records)
    if not header or "deployment" not in header:
        return cal.summarize(records, tier, default, check, **kwargs)
    current = check_capture(header, tier)
    report = cal.summarize(records, tier, current, check, **kwargs)
    report.update(router_default=default, current_credit=current)
    for row in report.get("results", []):
        if "default" in row:
            row["current"] = row.pop("default")
        for phase in ("holdout", "boundary"):
            if phase in row:
                section = row[phase]
                section["current"] = section.pop("default")
        row["action"], row["explanation"] = recommendation(row)
    return report


def recommendation(row):
    if row["status"] != "verified":
        return "INVALID", "First tokens differed. Investigate before retrying."
    if row["reason"] == "candidate_for_replay":
        return (
            "CANDIDATE_FOR_REPLAY",
            "Test with representative traffic on isolated workers.",
        )
    if row["reason"] == "unstable_gpu_savings":
        return (
            "INSUFFICIENT_EVIDENCE",
            "GPU savings are unstable. Collect more paired trials.",
        )
    if row["reason"] == "no_strict_split":
        return (
            "KEEP_CURRENT",
            "No aligned GPU prefix strictly separates the two scores.",
        )
    if row["reason"] == "boundary_inconclusive_or_worse":
        return "KEEP_CURRENT", "No reliable gain at the decision boundary."
    if not row["holdout"]["strict_flips"]:
        return "KEEP_CURRENT", "No strict choice changes in the general holdout."
    return "KEEP_CURRENT", "The general holdout did not establish a robust improvement."


def ci(bounds):
    return f"[{bounds[0]:.3f}, {bounds[1]:.3f}]"


def describe(report):
    tier = report["tier"]
    flag = "--kv-penalty-" + FLAGS[tier]
    lines = [
        f"Offline {tier} calibration | {report['status']} | single worker",
        f"{report['model']} @ {report['revision']} | {report['hardware']} | vLLM {report['vllm']}",
        f"{flag} | default {report['router_default']} | current {report['current_credit']}",
        "Effective settings "
        + json.dumps(report["effective"], sort_keys=True, indent=2),
        "Keep the current setting in production. Candidates are per cell for replay only.",
    ]
    if "results" not in report:
        lines.append(
            "No estimate. Smoke check only."
            if report["status"] == "smoke_passed"
            else "Storage reads unverified. Functional evidence only."
        )
    for point in report.get("crossings", []):
        lines.append(
            f"Input {point['length']}, concurrency {point['concurrency']} | crossover {point['bracket_tokens'] or point['status']}"
        )
    for row in report.get("results", []):
        lines.append(
            f"Input/prefix/concurrency {list(row['cell'])} | {row['action']} | {row['explanation']}"
        )
        if row["status"] != "verified":
            continue
        lines.append(
            f"  Saved {row[tier + '_saved_ms']:.2f} ms (95% CI {ci(row[tier + '_saved_ci95'])})"
        )
        times = [f"{mode} {row[mode]['mean_ms']:.2f}" for mode in ("cold", "gpu", tier)]
        lines.append("  Mean TTFT (ms) | " + " | ".join(times))
        if row["savings_ratio"] is not None:
            lines.append(
                f"  Ratio {row['savings_ratio']:.4f} (95% CI {ci(row['ratio_ci95'])})"
            )
            for phase in ("holdout", "boundary"):
                if phase in row:
                    group = row[phase]
                    lines.append(
                        f"  {phase} | flips {group['strict_flips']}/{group['rounds']} | gain {group['gain_ms']:.2f} ms (95% CI {ci(group['gain_ci95_ms'])})"
                    )
        if row[tier + "_credit"] is not None:
            lines.append(f"  Isolated replay only: {flag} {row[tier + '_credit']}")
    return "\n".join(lines) + "\n"


def execute(args, producer, reader):
    configure(args)
    if args.preflight:
        print(json.dumps(dict(deployment=args.deployment, cells=args.cells), indent=2))
        return
    reports = [Path(str(args.path) + suffix) for suffix in (".json", ".txt")]
    if args.profile and any(p.exists() for p in reports):
        raise ValueError("choose a fresh capture and report path")
    with args.path.open("x", encoding="utf-8") as out:
        for record in producer(args):
            print(json.dumps(record, allow_nan=False), file=out, flush=True)
    with args.path.open(encoding="utf-8") as src:
        summary = reader(map(json.loads, src))
    result = json.dumps(summary, indent=2, allow_nan=False)
    if not args.profile:
        print(result)
        return
    text = describe(summary)
    for path, body in zip(reports, (result + "\n", text)):
        with path.open("x", encoding="utf-8") as out:
            out.write(body)
    print(text, end="")

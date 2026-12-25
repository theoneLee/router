"""Build matched AgentBench arms from checked local measurements."""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from functools import partial
from pathlib import Path


def add_options(commands):
    sub = commands.add_parser(
        "replay", help="prepare AgentBench cases, optionally run on isolated GPUs"
    )
    sub.add_argument("capture", type=Path)
    sub.add_argument("--out", type=Path, required=True)
    sub.add_argument("--trace", type=Path, required=True, help="local TraceLab JSONL")
    sub.add_argument("--sessions", type=int, required=True)
    sub.add_argument("--requests", type=int, required=True)
    sub.add_argument("--clients", type=int, nargs="+", required=True)
    sub.add_argument("--workers", type=int, default=2)
    sub.add_argument(
        "--ttft-slo-ms", type=float, help="client TTFT objective for goodput"
    )
    sub.add_argument(
        "--root", type=Path, help="scratch parent on the measured disk mount"
    )
    sub.add_argument(
        "--execute", action="store_true", help="start isolated workers for each arm"
    )


def cases(report, args):
    """Preserve a common model, trace, worker layout and unrelated credits."""
    tier = {"cpu": "host", "disk": "disk"}[report["tier"]]
    if report["status"] not in ("measured", "partial"):
        raise ValueError("replay needs a complete scan with verified transfers")
    if args.workers < 2 or not 0 < args.sessions <= args.requests:
        raise ValueError("require two or more workers and a complete trace inventory")
    if len(set(args.clients)) != len(args.clients) or not all(
        0 < c <= args.sessions for c in args.clients
    ):
        raise ValueError("use distinct client counts within the session count")
    if tier == "disk" and (not args.root or not args.root.is_dir()):
        raise ValueError("provide --root on the disk mount for replay")
    if args.ttft_slo_ms is not None and not (0 < args.ttft_slo_ms < math.inf):
        raise ValueError("TTFT objective must be a positive number of milliseconds")
    profile = report["deployment"]
    engine = profile["engine"]
    worker = {k: v for k, v in engine.items() if k != "model"}
    worker.update(
        cpu_kv_bytes=profile["offloading"]["cpu_kv_bytes"],
        blocks_per_chunk=profile["offloading"]["blocks_per_chunk"],
    )
    if tier == "disk":
        worker["fs_scratch_parent"] = str(args.root.resolve())
    trace = args.trace.resolve()
    digest = hashlib.sha256()
    sessions = set()
    requests = 0
    with trace.open("rb") as source:
        for line in source:
            digest.update(line)
            record = json.loads(line)
            sessions.add((record["provider"], record["session_id"]))
            requests += 1
            if (
                record["input_tokens_total"] + record["output_tokens"]
                > engine["max_model_len"]
            ):
                raise ValueError(f"trace request {requests} exceeds max_model_len")
    if (len(sessions), requests) != (args.sessions, args.requests):
        raise ValueError("trace inventory differs from expected sessions or requests")
    credits = {
        f"kv_penalty_{name}": profile["router"][name + "_credit"]
        for name in ("host", "disk")
    }
    key = f"kv_penalty_{tier}"
    values = {"current": report["current_credit"], "zero": 0, "full": 1}
    for row in report["results"]:
        if row["action"] == "CANDIDATE_FOR_REPLAY":
            credit = row[report["tier"] + "_credit"]
            if credit not in values.values():
                values[f"candidate_{len(values) - 2}"] = credit
    for name, weight in values.items():
        if name in ("zero", "full") and weight == values["current"]:
            continue
        yield dict(
            id=f"tier_{tier}_{name}",
            runtime=dict(
                model=engine["model"],
                trace_path=str(trace),
                trace_type="tracelab",
                trace_sha256=digest.hexdigest(),
                endpoint="/v1/chat/completions",
            ),
            benchmark_params={
                "task-num": args.sessions,
                "max-concurrency": args.clients,
                "max_inflight": 1,
                "gap_scale": 1.0,
            },
            workers=dict(count=args.workers, protocol="grpc", per_worker=worker),
            router_params=dict(
                protocol="grpc",
                policy="kv_aware",
                router_temperature=0,
                **{**credits, key: weight},
            ),
        )


def metrics(out, objective):
    """Preserve the suite's validation verdict. A pass is not proof of tier usage."""
    stats = json.loads((out / "calibration.json").read_text())
    if not stats["ok"]:
        raise ValueError(f"invalid AgentBench result in {out}")
    result = dict(
        arm=out.name,
        ttft_s=stats["ttft_s"],
        throughput_tok_s=stats["throughput_tok_s"],
        worker_requests=stats["worker_requests"],
        prefill=stats["prefill"],
    )
    if objective is not None:
        rows = [
            json.loads(line)
            for line in (out / "result/requests.jsonl").read_text().splitlines()
            if line.strip()
        ]
        seconds = stats["makespan_seconds"]
        if (
            len(rows) != stats["success"]
            or not seconds
            or not all(
                row["status"] == "success"
                and row.get("started_at")
                and row.get("finished_at")
                for row in rows
            )
        ):
            raise ValueError(f"incomplete interval for goodput in {out}")
        good = sum(row["ttft_seconds"] * 1000 <= objective for row in rows)
        result.update(ttft_slo_ms=objective, goodput_req_s=good / seconds)
    return result


def execute(paths, args):
    """Use the existing stack and request-inventory checks, outside normal CI."""
    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
    from tests.python.e2e.perf.router_policy.case_loader import (
        load_router_policy_case,
        prepare_trace,
    )
    from tests.python.e2e.perf.router_policy.stack_launcher import (
        run_router_policy_cell,
    )
    from tests.python.e2e.perf.router_policy.test_router_policy_scenarios import (
        validate_replay,
    )

    if os.environ.get("MODEL") or os.environ.get("VLLM_ROUTER_MODEL"):
        raise ValueError("unset model overrides for matched replay")
    validate = partial(
        validate_replay, expected_inventory=(args.sessions, args.requests)
    )
    results = []
    for count in args.clients:
        for path in paths:
            case = load_router_policy_case(path.resolve(), concurrency=count)
            out = args.out / f"{case.id}-c{count}"
            prepare_trace(
                case.trace_path, out_dir=out, expected_sha256=case.trace_sha256
            )
            run_router_policy_cell(case, replay_validator=validate, out_dir=out)
            results.append(metrics(out, args.ttft_slo_ms))
    return results


def prepare(report, args):
    arms = list(cases(report, args))
    args.out.mkdir()
    paths = []
    for arm in arms:
        path = args.out / (arm["id"] + ".json")
        path.write_text(
            json.dumps(arm, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        paths.append(path)
    print("Replay arms:", ", ".join(path.name for path in paths))
    print(
        "Only controls and per-cell candidates. Confirm tier visibility, dispatch and service metrics before rollout."
    )
    manifest = dict(
        case_files=[path.name for path in paths],
        requests=args.requests,
        tier=report["tier"],
        current=report["current_credit"],
        ttft_slo_ms=args.ttft_slo_ms,
        status="PREPARED",
    )
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if args.execute:
        results = execute(paths, args)
        summary = dict(status="REVIEW_REQUIRED", arms=results)
        (args.out / "comparison.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n"
        )

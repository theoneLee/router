"""Observe vLLM 0.35 MooncakeStoreConnector on a dedicated TCP store."""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
import time
import uuid
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

if __package__:
    from . import external_store as store, host_credit as host
else:
    import external_store as store
    import host_credit as host


def check_path(batch, profile, mode):
    host.validate(batch, offload_mode="external")
    off = profile["deployment"]["offloading"]
    topo = profile["topology"]
    if profile["client"] != store.config(off):
        raise ValueError("Mooncake client settings differ from profile")
    remote = store.separated(topo, off)
    io = batch["io"]
    if not all(math.isfinite(x) and x >= 0 for x in io.values()):
        raise ValueError("invalid external timing")
    if mode != "external":
        if batch["transfers"] or any(io.values()):
            raise ValueError("unexpected external read on baseline")
        return True
    transfers = batch["transfers"]
    keys = [r["key"] for r in transfers]
    if (
        not keys
        or len(set(keys)) != len(keys)
        or sorted(keys) != sorted(batch["seeded"])
        or any(
            r["owner"] != topo["owner"]
            or not r["bytes"]
            or r["bytes"] != r["requested"]
            for r in transfers
        )
        or sum(r["bytes"] for r in transfers)
        != batch["counters"]["kv_offload_load_bytes"]
        or io["network_seconds"] <= 0
        or io["gpu_seconds"] != io["network_seconds"]
        or io["dequeues"] != batch["concurrency"]
    ):
        raise ValueError("incomplete external restore or queue evidence")
    return remote


def summarize(records):
    return host.operator.summarize(records, "external", 0.6, check_path, enrich=metrics)


def metrics(row, trials):
    for key in ("queue_seconds", "network_seconds"):
        row["external"][key] = sum(t["external"]["io"][key] for t in trials) / len(
            trials
        )


@contextmanager
def observe(service, receiver):
    """Time completed connector operations without issuing extra timed RPCs."""
    writes, reads, queued = [], [], {}
    stats = dict(network_seconds=0.0, queue_seconds=0.0, dequeues=0)
    put, get = service.put, service.get
    q = service.load_queue
    enqueue, start_load = q.put, receiver._load_request

    def save(keys, *args):
        results = put(keys, *args)
        writes.extend(k for k, r in zip(keys, results, strict=True) if r >= 0)
        return results

    def load(keys, addrs, sizes):
        start = time.perf_counter()
        results = get(keys, addrs, sizes)
        stats["network_seconds"] += time.perf_counter() - start
        for key, parts, result in zip(keys, sizes, results, strict=True):
            reads.append(dict(key=key, requested=sum(parts), bytes=result))
        return results

    def push(item, *args, **kwargs):
        queued[id(item)] = time.perf_counter()
        return enqueue(item, *args, **kwargs)

    def receive(item):
        stats["queue_seconds"] += time.perf_counter() - queued.pop(id(item))
        stats["dequeues"] += 1
        return start_load(item)

    with patch.object(service, "put", save), patch.object(
        service, "get", load
    ), patch.object(q, "put", push), patch.object(receiver, "_load_request", receive):
        yield writes, reads, stats


def wait_for_saves(llm, service):
    deadline = time.monotonic() + 30
    engine = llm.llm_engine
    connector = engine.engine_core.engine_core.scheduler.get_kv_connector()
    # The sender finishing a put does not release the GPU block references.
    # The scheduler receives the completion on a subsequent engine step.
    while service.save_queue.unfinished_tasks or connector.has_pending_push_work():
        if time.monotonic() > deadline:
            raise RuntimeError("Mooncake store writes failed to drain")
        if service.save_queue.unfinished_tasks:
            time.sleep(0.002)
        else:
            engine.step()


def measure(args):
    off = args.deployment["offloading"]
    conf = store.config(off)
    with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
        cfg = Path(tmp) / "store.json"
        cfg.write_text(json.dumps(conf), encoding="utf-8")
        os.environ.update(
            MOONCAKE_CONFIG_PATH=str(cfg),
            MOONCAKE_REQUESTER_LOCAL_HOSTNAME=off["worker_ip"],
            MC_TCP_BIND_ADDRESS=off["worker_ip"],
            VLLM_MOONCAKE_LOAD_RECV_THREADS="1",
        )
        host.scan_worker()
        from vllm.distributed.kv_transfer.kv_transfer_state import get_kv_transfer_group
        from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import worker

        # Observe the config actually passed to Store.setup, including zero local capacity.
        with patch.object(
            worker, "setup_mooncake_store", wraps=worker.setup_mooncake_store
        ) as setup:
            llm, sampling, profile = host.create_worker(args)
        setup.assert_called_once()
        actual = setup.call_args.args[1]
        effective = {k: getattr(actual, k) for k in conf}
        if effective != conf or setup.call_args.kwargs.get("engine") is not None:
            raise ValueError("expected a standalone, memory-only Mooncake client")
        connector = get_kv_transfer_group().connector_worker
        service = connector.store_service
        (receiver,) = connector.kv_recv_threads
        topology = store.identify(service.store, off)
        profile.update(
            topology=topology, client=effective, namespace=uuid.uuid4().hex + "-"
        )
        # Install once for the whole run. Time the receiver at _load_request
        # entry because it can already be blocked in Queue.get at installation.
        writes, reads, stats = stack.enter_context(observe(service, receiver))
        llm.generate([{"prompt_token_ids": [1, 2, 3]}], sampling, use_tqdm=False)
        wait_for_saves(llm, service)

        def path(prompts, mode, prefix, salt):
            # Never reset the connector. Its reset operation deletes all keys.
            host.reset(llm, False)
            writes.clear()
            inputs = [dict(p, cache_salt=salt) for p in prompts]
            if mode != "cold":
                warm = [
                    dict(p, prompt_token_ids=p["prompt_token_ids"][:prefix] + [0])
                    for p in inputs
                ]
                llm.generate(warm, sampling, use_tqdm=False)
                wait_for_saves(llm, service)
            seeded = list(writes) if mode == "external" else []
            if mode == "external":
                host.reset(llm, False)
            reads.clear()
            stats.update(network_seconds=0.0, queue_seconds=0.0, dequeues=0)
            batch = host.timed_burst(llm, sampling, profile, inputs, mode, prefix, salt)
            wait_for_saves(llm, service)
            for rec in reads:
                rec["owner"], n = store.replica(service.store, rec["key"])
                if n != rec["bytes"]:
                    raise ValueError("stored size differs from Mooncake response")
            # Native Store.get writes into registered GPU regions. The observed
            # call and the return byte counts include the transfer to GPU.
            batch["counters"]["kv_offload_load_bytes"] = sum(r["bytes"] for r in reads)
            return dict(
                batch,
                seeded=seeded,
                transfers=list(reads),
                io=dict(stats, gpu_seconds=stats["network_seconds"]),
            )

        yield from host.capture(args, llm, profile, "external", 0.6, check_path, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    host.scan_options(commands)
    args = parser.parse_args()
    if not args.profile:
        parser.error("Mooncake requires a dedicated profile")
    host.operator.execute(args, measure, summarize, backend="mooncake")


if __name__ == "__main__":
    main()

"""Observe native vLLM 0.35.0 fs promotions on one isolated Linux worker."""

import os
import subprocess
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch


def read_bytes():
    # The fs thread performs the synchronous read. Process-wide I/O can
    # include model loading, unrelated background work and other requests.
    try:
        with open("/proc/thread-self/io") as src:
            for line in src:
                if line.startswith("read_bytes:"):
                    return int(line.split()[1])
    except OSError:
        pass
    return None


def mount_info(root):
    fields = (
        subprocess.check_output(
            ["findmnt", "-T", str(root), "-n", "-o", "FSTYPE,MAJ:MIN"], text=True
        )
        .splitlines()[0]
        .split()
    )
    fs, dev = fields
    device = Path("/sys/dev/block", dev)
    return dict(
        filesystem=fs,
        device=dev,
        block_device=device.resolve().name if device.exists() else None,
    )


def preflight(root):
    """Exercise a fresh aligned read before constructing an engine."""
    import mmap
    from vllm.v1.kv_offload.tiering.fs import io

    size = 4 * 1024**2
    path = root / "probe"
    direct = io.probe_o_direct(str(root))
    data = os.urandom(size)
    controls = {}
    with mmap.mmap(-1, size) as buf, memoryview(buf) as view:
        buf[:] = data
        io.batch_store_block([str(path)], view, [0], size, direct)
        prepare([path], False)
        for mode in (
            ["buffered_cold", "buffered_hot", "direct"]
            if direct
            else ["buffered_cold", "buffered_hot"]
        ):
            buf[:] = bytes(size)
            before = read_bytes()
            start = time.perf_counter_ns()
            io.batch_load_block([str(path)], view, [0], size, mode == "direct")
            elapsed = time.perf_counter_ns() - start
            after = read_bytes()
            if buf[:] != data:
                raise ValueError("fs preflight content mismatch")
            controls[mode] = dict(
                read_bytes=None if before is None or after is None else after - before,
                elapsed_ns=elapsed,
            )
    path.unlink()
    modes = ["direct"] if direct else ["buffered_cold", "buffered_hot"]
    return dict(
        **mount_info(root),
        direct=direct,
        probe_size=size,
        probe_reads=[controls[k]["read_bytes"] for k in modes],
        controls=controls,
    )


def prepare(paths, direct, *, hot=False):
    for path in paths:
        with path.open("rb+") as src:
            os.fsync(src.fileno())
            if not direct:
                if hot:
                    src.read()
                else:
                    os.posix_fadvise(src.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


@contextmanager
def observe_fs(root):
    """Record successful stores and reads without changing cache lookup results."""
    from vllm.v1.kv_offload.tiering.fs import manager

    load, store = manager.batch_load_block, manager.batch_store_block
    writes, reads = [], []

    def capture_store(paths, *args):
        count = store(paths, *args)
        writes.extend(Path(path).relative_to(root).as_posix() for path in paths)
        return count

    def capture_load(paths, view, offsets, size, direct):
        before = read_bytes()
        start = time.perf_counter_ns()
        load(paths, view, offsets, size, direct)
        elapsed = time.perf_counter_ns() - start
        after = read_bytes()
        reads.append(
            dict(
                files=[Path(path).relative_to(root).as_posix() for path in paths],
                stride=size,
                direct=direct,
                tid=threading.get_native_id(),
                start_ns=start,
                elapsed_ns=elapsed,
                read_bytes=None if before is None or after is None else after - before,
            )
        )

    with patch.object(manager, "batch_store_block", capture_store), patch.object(
        manager, "batch_load_block", capture_load
    ):
        yield writes, reads


# vLLM's public get_metrics casts counters to integers, losing fractional seconds.
# Prometheus creates a counter family before the first labeled child exists.
COUNTERS = {
    "kv_offload_tiering_read_bytes": "fs_bytes",
    "kv_offload_tiering_read_time": "fs_seconds",
    "kv_offload_tiering_promotion_job_failures": "promotion_failures",
    "kv_offload_tiering_promotion_allocation_failures": "allocation_failures",
    "kv_offload_tiering_cascade_job_failures": "write_failures",
    "kv_offload_load_time": "gpu_seconds",
}


def snapshot(registry):
    result = {}
    for family in registry.collect():
        name = family.name.removeprefix("vllm:")
        key = COUNTERS.get(name)
        if key is None and name != "kv_offload_tiering_promotion_latency_seconds":
            continue
        suffix = "_total" if key else "_sum"
        result[key or "promotion_seconds"] = sum(
            sample.value
            for sample in family.samples
            if sample.name == family.name + suffix
            and sample.labels.get("tier", "1:fs") == "1:fs"
            and sample.labels.get("result", "success") == "success"
        )
    missing = (set(COUNTERS.values()) | {"promotion_seconds"}) - result.keys()
    if missing:
        raise ValueError(f"missing offload metric families: {sorted(missing)}")
    return result

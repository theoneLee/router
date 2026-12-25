"""Run a dedicated Mooncake Store owner or verify visibility from a second client."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import ipaddress
import json
import os
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

if __package__:
    from . import tier_profile
else:
    import tier_profile


def node():
    return hashlib.sha256(
        Path("/proc/sys/kernel/random/boot_id").read_bytes()
    ).hexdigest()


def config(off):
    ip = off["cache_ip"]
    return dict(
        protocol="tcp",
        mode="standalone-store",
        global_segment_size=0,
        metadata_server=f"http://{ip}:{off['metadata_port']}/metadata",
        master_server_address=f"{ip}:{off['rpc_port']}",
        local_buffer_size=off["buffer_bytes"],
        enable_offload=False,
    )


@contextmanager
def client(off, *, owner=False):
    from mooncake.store import MooncakeDistributedStore

    conf = config(off)
    store = MooncakeDistributedStore()
    address = off["cache_ip" if owner else "worker_ip"]
    size = off["segment_bytes"] if owner else 0
    if (
        store.setup(
            address,
            conf["metadata_server"],
            size,
            off["buffer_bytes"],
            "tcp",
            "",
            conf["master_server_address"],
        )
        != 0
    ):
        raise RuntimeError("Mooncake client setup failed")
    try:
        yield store
    finally:
        store.close()


def replica(store, key):
    desc = store.get_replica_desc(key)
    if len(desc) != 1 or not desc[0].is_memory_replica():
        raise ValueError("expected exactly one memory replica")
    buf = desc[0].get_memory_descriptor().buffer_descriptor
    return buf.transport_endpoint, buf.size


def marker(off):
    return "router-calibration-owner-" + off["run_id"]


def serve(store, off, seconds):
    key = marker(off)
    record = dict(
        cache_node=node(),
        owner=store.get_hostname(),
        segment_bytes=off["segment_bytes"],
    )
    if store.is_exist(key) != 0 or store.put(key, json.dumps(record).encode()) != 0:
        raise RuntimeError("owner key exists or publish failed. Use a fresh run_id")
    try:
        print(json.dumps(record), flush=True)
        time.sleep(seconds)
    except KeyboardInterrupt:
        pass
    finally:
        store.remove(key, True)


def identify(store, off):
    key = marker(off)
    info = json.loads(store.get(key))
    if replica(store, key)[0] != info["owner"]:
        raise ValueError("owner marker is outside the dedicated segment")
    info.update(worker_node=node(), requester=store.get_hostname())
    separated(info, off)
    return info


def separated(info, off):
    if (
        info["owner"].rsplit(":", 1)[0] != off["cache_ip"]
        or info["requester"].rsplit(":", 1)[0] != off["worker_ip"]
        or info["segment_bytes"] != off["segment_bytes"]
        or info["requester"] == info["owner"]
    ):
        raise ValueError("unexpected Mooncake segment or requester")
    return (
        info["cache_node"] != info["worker_node"]
        and all(
            isinstance(info[k], str) and len(info[k]) == 64
            for k in ("worker_node", "cache_node")
        )
        and off["cache_ip"] != off["worker_ip"]
        and not any(
            ipaddress.ip_address(off[k]).is_loopback for k in ("cache_ip", "worker_ip")
        )
    )


def read_into_buffers(receiver, key, payload):
    # Exercise the same scatter read API as the vLLM connector on host memory.
    size = len(payload)
    buffer = ctypes.create_string_buffer(size)
    address = ctypes.addressof(buffer)
    if receiver.register_buffer(address, size) != 0:
        raise RuntimeError("probe buffer registration failed")
    try:
        half = size // 2
        result = receiver.batch_get_into_multi_buffers(
            [key], [[address, address + half]], [[half, size - half]]
        )
        if result != [size] or buffer.raw != payload:
            raise ValueError(f"unexpected multi-buffer read result {result}")
        return result[0]
    finally:
        receiver.unregister_buffer(address)


def probe(off):
    """Two zero-capacity clients use only this probe's unique key."""
    with client(off) as sender, client(off) as receiver:
        topology = identify(receiver, off)
        key = "router-probe-" + uuid.uuid4().hex
        payload = os.urandom(2**20)
        if receiver.is_exist(key) != 0 or sender.put(key, payload) != 0:
            raise RuntimeError("visibility precondition or put failed")
        try:
            if (
                receiver.is_exist(key) != 1
                or replica(receiver, key) != (topology["owner"], len(payload))
                or receiver.get(key) != payload
            ):
                raise ValueError("unverified or incorrect shared value")
            loaded = read_into_buffers(receiver, key, payload)
        finally:
            if sender.remove(key, True) != 0:
                raise RuntimeError("probe cleanup failed")
        if receiver.is_exist(key) != 0:
            raise ValueError("probe key remained visible")
        return dict(
            status="functional_only",
            external_credit=None,
            topology=topology,
            separate_nodes=separated(topology, off),
            bytes_verified=len(payload),
            scatter_read_bytes=loaded,
            removed=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("serve", "probe"))
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--seconds", type=int, default=1800)
    args = parser.parse_args()
    profile = json.loads(args.profile.read_text())
    tier_profile.plan(profile)
    off = profile["offloading"]
    if off["backend"] != "mooncake":
        parser.error("use a dedicated Mooncake profile")
    os.environ["MC_TCP_BIND_ADDRESS"] = off[
        "cache_ip" if args.operation == "serve" else "worker_ip"
    ]
    if args.operation == "serve":
        with client(off, owner=True) as store:
            serve(store, off, args.seconds)
    else:
        print(json.dumps(probe(off), indent=2))


if __name__ == "__main__":
    main()

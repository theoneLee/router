"""CPU-only evidence, sampling and output checks for tier calibration."""

import csv
import hashlib
import json
import queue
import subprocess
import sys
from types import SimpleNamespace

import pytest

from tests.python.e2e.perf.router_policy import (
    calibrate,
    external_credit as external,
    external_store,
    host_credit,
    tier_calibration as cal,
    tier_profile,
    tier_report,
)
from tests.python.unit.test_tier_profile import ROOT, profile

pytestmark = [pytest.mark.ready, pytest.mark.cpu]


def fixture(tier="cpu", remote=False):
    p = profile("external" if tier == "external" else "demo")
    p["workload"].update(input_lengths=[512], prefix_tokens=[128, 256], seed=100)
    off = p["offloading"]
    if remote:
        off.update(worker_ip="192.0.2.2", cache_ip="192.0.2.1")
    effective = dict(
        engine=p["engine"].copy(),
        offloading=off.copy(),
        gpu_blocks=2048,
        spec=tier_profile.SPECS[tier],
    )
    header = dict(
        deployment=p,
        num_cells=2,
        effective=effective,
        model=p["engine"]["model"],
        revision=p["engine"]["revision"],
        hardware="fixture",
        vllm="0.35.0",
        kv_bpt=128,
        blocks_per_chunk=1,
        repeats=6,
        environment={"python": "fixture"},
    )
    if tier == "external":
        header.update(
            client=external_store.config(off),
            topology=dict(
                cache_node="c" * 64,
                worker_node=("e" if remote else "c") * 64,
                segment_bytes=off["segment_bytes"],
                owner=off["cache_ip"] + ":9000",
                requester=off["worker_ip"] + ":9001",
            ),
        )
    else:
        effective.update(cpu_chunk_bytes=2048, cpu_chunks=off["cpu_kv_bytes"] // 2048)
    args = SimpleNamespace(seed=100, cells=tier_profile.plan(p), smoke_only=False)
    engine = SimpleNamespace(
        cache_config=SimpleNamespace(num_gpu_blocks=2048),
        model_config=SimpleNamespace(get_vocab_size=lambda: 100),
    )
    llm = SimpleNamespace(llm_engine=SimpleNamespace(vllm_config=engine))

    def path(prompts, mode, prefix, salt):
        hit = prefix if mode != "cold" else 0
        size = hit * 128 if mode == tier else 0
        ms = 15 if mode == "cold" else 11 if mode == tier else 5
        batch = dict(
            mode=mode,
            salt=salt,
            length=512,
            prefix=prefix,
            concurrency=1,
            kv_bpt=128,
            blocks_per_chunk=1,
            seconds=0.03,
            prompt_digest=hashlib.sha256(json.dumps(prompts).encode()).hexdigest(),
            rows=[dict(ttft=ms, cached=hit, preemptions=0, token=12)],
            counters=dict(
                prefix_cache_hits=prefix if mode == "gpu" else 0,
                external_prefix_cache_hits=prefix if mode == tier else 0,
                kv_offload_load_bytes=size,
            ),
            io=dict(gpu_seconds=0.001 if size else 0),
        )
        if tier == "external":
            batch.update(
                transfers=[
                    dict(
                        key=salt,
                        bytes=size,
                        requested=size,
                        owner=header["topology"]["owner"],
                    )
                ]
                if size
                else [],
                seeded=[salt] if size else [],
            )
            batch["io"].update(
                network_seconds=batch["io"]["gpu_seconds"],
                queue_seconds=0.0001 if size else 0,
                dequeues=int(bool(size)),
            )
        return batch

    check = external.check_path if tier == "external" else host_credit.check_host
    return list(host_credit.capture(args, llm, header, tier, 0.8, check, path))


def test_stratified_rivals_and_strict_boundaries():
    rows = fixture()
    assert rows[0]["schema"] == cal.STRATIFIED
    report = tier_report.enrich(host_credit.summarize(rows))
    a, b = report["results"]
    assert a["holdout"]["gpu_prefixes"] == b["holdout"]["gpu_prefixes"]
    assert a["holdout"]["gpu_prefixes"] == [48, 128, 208, 304, 384, 464]
    for r in (a, b):
        split = r["boundary"]
        low, high = sorted(r["credited_tokens"])
        assert len(split["gpu_prefixes"]) > 1
        assert all(low < x < high and x % 16 == 0 for x in split["gpu_prefixes"])
        assert split["changed_decision_rate"] == 1 and split["ties"] == 0
        assert split["current"]["excess_ttft_ms"] == 6
        assert split["candidate"]["excess_ttft_ms"] == 0
    assert report["credit_curves"][0]["profitable_ratio"]["p50"] == 0.4


@pytest.mark.parametrize(
    "case", ["same_input", "different_input", "cpu", "gpu", "token", "env"]
)
def test_reject_bad_evidence(case):
    items = fixture()
    header = items[0]
    if case == "same_input":
        for p in items[2]["paths"].values():
            p["prompt_digest"] = items[1]["paths"]["cold"]["prompt_digest"]
    if case == "different_input":
        items[2]["paths"]["cpu"]["prompt_digest"] = "a" * 64
    if case == "cpu":
        header["effective"]["cpu_chunks"] -= 1
    if case == "gpu":
        header["effective"]["gpu_blocks"] = header["gpu_blocks"] = 1
    if case == "token":
        items[1]["paths"]["cpu"]["rows"][0]["token"] = None
    if case == "env":
        del header["environment"]
    with pytest.raises(ValueError):
        host_credit.summarize(items)


def test_summary_respects_sign_uncertainty_and_weighting():
    report = host_credit.summarize(fixture())
    a, b = report["results"]
    a.update(request_fraction=0.1, savings_ratio=0.2)
    b.update(request_fraction=0.9, savings_ratio=0.9)
    curve = next(tier_report.curves(report))
    assert curve["profitable_ratio"] == dict(p25=0.9, p50=0.9, p75=0.9)
    assert curve["weighting"] == "request_share"
    for row in (a, b):
        row.update(cpu_saved_ci95=[-2, -1], savings_ratio=-0.1)
    assert next(tier_report.curves(report))["replay_flags"] == ["--kv-penalty-host 0.0"]
    b["cpu_saved_ci95"] = [-2, 1]
    assert not next(tier_report.curves(report))["replay_flags"]
    b["savings_ratio"] = None
    assert next(tier_report.curves(report))["summary_status"] == "insufficient_coverage"


def test_export_and_independent_cpu_replay(tmp_path):
    items = fixture()
    raw = tmp_path / "raw.jsonl"
    raw.write_text("".join(json.dumps(x) + "\n" for x in items))
    out = tmp_path / "bundle"
    cmd = [
        sys.executable,
        "-S",
        str(ROOT / "calibrate.py"),
        "report",
        str(raw),
        "--out",
        str(out),
        "--json",
    ]
    report = json.loads(subprocess.check_output(cmd))
    saved = json.loads((out / "report.json").read_text())
    assert report["results"] == saved["results"]
    assert hashlib.sha256(raw.read_bytes()).hexdigest() == saved["samples_sha256"]
    assert (out / "samples.jsonl").read_bytes() == raw.read_bytes()
    assert json.loads((out / "deployment.json").read_text()) == items[0]["deployment"]
    with (out / "samples.csv").open() as src:
        records = list(csv.DictReader(src))
    assert len(records) == 3 * (len(items) - 1)
    assert set(x["phase"] for x in records) == {
        "matrix",
        "smoke",
        "holdout",
        "boundary",
    }
    doc = (out / "report.md").read_text()
    for s in (
        "p95",
        "Current excess ms",
        "Zero excess ms",
        "Full excess ms",
        "boundary",
        "holdout",
        "95% CI",
        "--tiers host",
    ):
        assert s in doc
    assert subprocess.run(cmd, capture_output=True).returncode


@pytest.mark.parametrize("remote", [False, True])
def test_remote_required_even_with_complete_transfers(remote):
    data = fixture("external", remote)
    report = external.summarize(data)
    assert report["current_credit"] == 0.6
    if not remote:
        assert len(data) == 2 and report["status"] == "functional_only"
        assert (
            not list(tier_report.curves(report)) and report["external_credit"] is None
        )
    else:
        assert report["status"] == "measured"
        row = report["results"][0]
        assert row["external"]["queue_seconds"] == pytest.approx(0.0001)
        assert row["external"]["network_seconds"] == pytest.approx(0.001)


@pytest.mark.parametrize(
    "bad", ["source", "baseline", "omitted", "short", "queue", "config", "wrong_key"]
)
def test_invalid_mooncake_receipt(bad):
    data = fixture("external", True)
    batch = data[1]["paths"]["external"]
    if bad == "source":
        batch["transfers"][0]["owner"] = "192.0.2.9:1000"
    if bad == "baseline":
        data[1]["paths"]["gpu"]["transfers"] = batch["transfers"]
    if bad == "omitted":
        batch["transfers"] = []
    if bad == "short":
        batch["transfers"][0]["bytes"] -= 16
    if bad == "queue":
        batch["io"]["dequeues"] = 0
    if bad == "config":
        data[0]["client"]["global_segment_size"] = 1024
    if bad == "wrong_key":
        batch["seeded"] = ["unrelated"]
    with pytest.raises(ValueError):
        external.summarize(data)


def test_observer_preserves_calls_and_restores_methods():
    q = queue.Queue()
    service = SimpleNamespace(
        put=lambda keys: [0], get=lambda *args: [24], load_queue=q
    )
    recv = SimpleNamespace(
        _load_request=lambda req: service.get(["a"], [[1, 2]], [[12, 12]])
    )
    original = recv._load_request
    with external.observe(service, recv) as (writes, reads, stats):
        service.put(["a"])
        q.put(object())
        assert recv._load_request(q.get()) == [24]
        assert stats["dequeues"] == 1 and stats["queue_seconds"] >= 0
        assert writes == ["a"] and reads == [dict(key="a", bytes=24, requested=24)]
    assert recv._load_request is original


def test_external_profile_stays_isolated(tmp_path):
    cmd = [
        sys.executable,
        "-S",
        calibrate.__file__,
        "run",
        "--out",
        tmp_path / "out",
        "--profile",
        ROOT / "profiles/external.json",
        "--tiers",
        "host",
    ]
    assert "dedicated" in subprocess.run(cmd, capture_output=True, text=True).stderr
    assert not (tmp_path / "out").exists()


def test_reweighted_bundle_keeps_mix_and_original_capture(tmp_path):
    raw = tmp_path / "raw.jsonl"
    raw.write_text("".join(json.dumps(x) + "\n" for x in fixture()))
    mix = dict(
        scenarios=[
            dict(
                name="selected",
                input_tokens=512,
                prefix_tokens=256,
                concurrency=1,
                weight=1,
            )
        ]
    )
    report = calibrate.read_capture(raw, mix)
    out = tmp_path / "review"
    tier_report.export(raw, report, out)
    saved = json.loads((out / "report.json").read_text())
    assert saved["analysis_mix"] == json.loads((out / "mix.json").read_text()) == mix
    assert "report repeat/host.jsonl --mix mix.json" in saved["repeat_command"]
    assert len(saved["results"]) == 2
    assert len(saved["credit_curves"][0]["curve"]) == 1
    assert saved["credit_curves"][0]["curve"][0]["prefix_tokens"] == 256
    assert (out / "samples.jsonl").read_bytes() == raw.read_bytes()


def test_store_completion_reaches_scheduler_after_sender_is_idle():
    # A completed background write can still pin blocks until the next step.
    pinned = [42]
    connector = SimpleNamespace(has_pending_push_work=lambda: bool(pinned))
    scheduler = SimpleNamespace(get_kv_connector=lambda: connector)
    core = SimpleNamespace(scheduler=scheduler)
    engine = SimpleNamespace(
        engine_core=SimpleNamespace(engine_core=core), step=pinned.pop
    )
    client = SimpleNamespace(save_queue=queue.Queue())
    external.wait_for_saves(SimpleNamespace(llm_engine=engine), client)
    assert not pinned

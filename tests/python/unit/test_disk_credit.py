"""CPU checks for the filesystem credit gate and offline analysis."""

import json
import sys
from types import SimpleNamespace

import pytest
from prometheus_client import CollectorRegistry, Counter, Histogram

from tests.python.e2e.perf.router_policy import disk_credit as dc, disk_io

pytestmark = [pytest.mark.ready, pytest.mark.cpu]


def sample(mode, prefix, salt, direct=True):
    disk = mode in ("disk", "hot")
    gpu = mode == "gpu"
    cached = prefix if disk or gpu else 0
    files = [f"{salt}-{i}" for i in range(prefix // 16)] if disk else []
    return dict(
        mode="disk" if disk else mode,
        prefix=prefix,
        length=128,
        concurrency=1,
        kv_bpt=128,
        blocks_per_chunk=1,
        salt=salt,
        stored=files,
        rows=[
            dict(
                cached=cached,
                preemptions=0,
                ttft=7 if disk else 5 if gpu else 15,
                token=42,
            )
        ],
        seconds=0.016,
        counters=dict(
            prefix_cache_hits=prefix if gpu else 0,
            external_prefix_cache_hits=prefix if disk else 0,
            kv_offload_load_bytes=prefix * 128 if disk else 0,
        ),
        reads=[
            dict(
                files=files,
                direct=direct,
                stride=4096,
                elapsed_ns=1000,
                read_bytes=0 if mode == "hot" else len(files) * 4096,
            )
        ]
        if disk
        else [],
        io=dict(
            fs_bytes=len(files) * 4096,
            fs_seconds=0.001 if disk else 0,
            promotion_seconds=0.002 if disk else 0,
            gpu_seconds=0.0001 if disk else 0,
            allocation_failures=0,
            write_failures=0,
            promotion_failures=0,
        ),
    )


def run(direct=True, *, prefixes=(64,)):
    profile = dict(
        cells=[[128, prefix, 1] for prefix in prefixes],
        num_cells=len(prefixes),
        vllm="0.35.0",
        kv_bpt=128,
        blocks_per_chunk=1,
        repeats=6,
        smoke_only=False,
        mount=dict(
            filesystem="ext4",
            direct=direct,
            probe_reads=[4194304, 0],
            probe_size=4194304,
        ),
    )
    yield profile
    for seed, (phase, rep, _, prefix, _, rival) in enumerate(dc.schedule(profile)):
        modes = list(dc.MODES)
        if phase == "smoke" and not direct:
            modes.append("hot")
        paths = {
            m: sample(m, rival if m == "gpu" else prefix, f"{seed}-{m}", direct)
            for m in modes
        }
        if phase == "holdout":
            paths["gpu"]["rows"][0]["ttft"] = 11
        yield dict(phase=phase, round=rep, seed=seed, paths=paths)


@pytest.mark.parametrize("direct", [True, False])
def test_measured_and_held_out(tmp_path, monkeypatch, capsys, direct):
    path = tmp_path / "raw.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in run(direct)))
    monkeypatch.setattr(sys, "argv", ["probe", "summarize", str(path)])
    dc.main()
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "measured"
    (row,) = result["results"]
    assert row["disk_credit"] == pytest.approx(0.8)
    assert row["ratio_ci95"] == pytest.approx([0.8, 0.8])
    assert row["candidate"]["regret_ms"] == 0
    assert row["default"]["regret_ms"] > 0
    assert row["disk"]["p95_ms"] == 7
    assert row["gpu"]["requests_per_second"] == 62.5
    assert row["disk"]["gpu_load_bytes"] == 8192
    assert row["disk"]["storage_read_bytes"] == 16384


@pytest.mark.parametrize("bad", [0, None, 8192, 32768])
def test_unverified_storage_stops_at_first_burst(bad):
    profile, smoke, *others = run()
    smoke["paths"]["disk"]["reads"][0]["read_bytes"] = bad
    result = dc.summarize([profile, smoke])
    assert result["status"] == "functional_only"
    assert result["disk_credit"] is None
    with pytest.raises(ValueError, match="stop condition"):
        dc.summarize([profile, smoke, *others])


def test_tmpfs_and_contaminated_hot_control_cannot_calibrate():
    profile, smoke, *_ = run()
    profile["mount"]["filesystem"] = "tmpfs"
    assert dc.summarize([profile, smoke])["status"] == "functional_only"
    profile, smoke, *_ = run(False)
    smoke["paths"]["hot"]["reads"][0]["read_bytes"] = 16384
    assert dc.summarize([profile, smoke])["status"] == "functional_only"


@pytest.mark.parametrize(
    "key",
    [
        "promotion_failures",
        "allocation_failures",
        "write_failures",
        "fs_bytes",
        "fs_seconds",
        "gpu_seconds",
        "promotion_seconds",
    ],
)
def test_corrupt_or_failed_transfer(key):
    data = list(run())
    data[1]["paths"]["disk"]["io"][key] = 1 if key.endswith("failures") else 0
    with pytest.raises(ValueError):
        dc.summarize(data)


def test_wrong_files_reused_namespaces_and_token_mismatch():
    for change in (
        dict(stored=["other"]),
        dict(salt="0-gpu"),
        dict(rows=[dict(cached=64, ttft=10, token=43, preemptions=0)]),
    ):
        data = list(run())
        data[1]["paths"]["disk"].update(change)
        with pytest.raises(ValueError):
            dc.summarize(data)


@pytest.mark.parametrize("index,phase", [(2, "matrix"), (14, "holdout")])
def test_token_mismatch_quarantines_the_entire_cell(index, phase):
    records = list(run(prefixes=(64, 96)))
    records[index]["paths"]["cold"]["rows"][0]["token"] = 1
    report = dc.summarize(records)
    assert report["status"] == "partial"
    cell, other = report["results"]
    assert other["status"] == "verified" and other["disk_credit"] == pytest.approx(0.8)
    assert cell["status"] == "invalid_outputs"
    assert cell["first_token_mismatches"][phase] == 1
    assert cell["disk_credit"] is None
    assert "savings_ratio" not in cell and "candidate" not in cell


def test_reject_partial_and_duplicate_capture():
    data = list(run())
    for records in ([], data[:-1], data + [data[-1]], data[:3] + data[2:]):
        with pytest.raises(ValueError):
            dc.summarize(records)
    data[1]["paths"]["gpu"]["reads"] = data[1]["paths"]["disk"]["reads"]
    with pytest.raises(ValueError, match="unexpected fs"):
        dc.summarize(data)


def test_unstable_denominator_or_losing_candidate():
    data = list(run())
    for trial in data[2:8]:
        trial["paths"]["gpu"]["rows"][0]["ttft"] = 14.5
    (row,) = dc.summarize(data)["results"]
    assert row["disk_credit"] is None and row["savings_ratio"] is None
    assert row["disk_saved_ms"] == 8
    data = list(run())
    for trial in data[8:]:
        trial["paths"]["gpu"]["rows"][0]["ttft"] = 5
    (row,) = dc.summarize(data)["results"]
    assert row["disk_credit"] is None and row["savings_ratio"] == 0.8


def test_fractional_seconds_and_lazy_failure_series():
    registry = CollectorRegistry()
    with pytest.raises(ValueError, match="missing"):
        disk_io.snapshot(registry)
    for key in disk_io.COUNTERS:
        c = Counter("vllm:" + key, key, ["tier"], registry=registry)
        if key.endswith("read_time"):
            c.labels("1:fs").inc(0.0003)
            c.labels("2:fs").inc(1)
    h = Histogram(
        "vllm:kv_offload_tiering_promotion_latency_seconds",
        "time",
        ["tier", "result"],
        registry=registry,
    )
    h.labels("1:fs", "success").observe(0.0005)
    delta = disk_io.snapshot(registry)
    assert delta["fs_seconds"] == 0.0003
    assert delta["promotion_seconds"] == 0.0005
    assert delta["promotion_failures"] == 0


def test_reject_duplicate_aligned_prefix():
    args = SimpleNamespace(
        lengths=[128],
        concurrency=[1],
        blocks_per_chunk=1,
        hit_percent=[50, 51],
        repeats=1,
    )
    with pytest.raises(ValueError, match="duplicate"):
        dc.planned_cells(args)


@pytest.mark.parametrize(
    "verified,expected", [(True, "smoke_passed"), (False, "functional_only")]
)
def test_producer_stops_before_second_trial(tmp_path, monkeypatch, verified, expected):
    config = SimpleNamespace(
        cache_config=SimpleNamespace(num_gpu_blocks=2048),
        model_config=SimpleNamespace(get_vocab_size=lambda: 1000),
    )
    connector = SimpleNamespace(has_pending_push_work=lambda: False)
    scheduler = SimpleNamespace(get_kv_connector=lambda: connector)
    engine = SimpleNamespace(
        vllm_config=config,
        engine_core=SimpleNamespace(engine_core=SimpleNamespace(scheduler=scheduler)),
    )
    llm = SimpleNamespace(llm_engine=engine, generate=lambda *a, **kw: [])
    calls = []
    profile, smoke, *_ = run()
    if not verified:
        smoke["paths"]["disk"]["reads"][0]["read_bytes"] = 0

    def create(args, **options):
        assert options["spec_name"] == "TieringOffloadingSpec"
        assert options["secondary_tiers"][0]["type"] == "fs"
        return llm, None, profile

    def path(llm, sampling, root, profile, prompts, mode, prefix, salt, hot):
        calls.append((mode, prompts))
        assert len(calls) <= 3
        return smoke["paths"][mode]

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(__version__="0.35.0"))
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setenv("VLLM_USE_SIMPLE_KV_OFFLOAD", "0")
    monkeypatch.setattr(disk_io, "preflight", lambda root: profile["mount"])
    monkeypatch.setattr(dc.host, "create_worker", create)
    monkeypatch.setattr(dc, "measure_path", path)
    args = SimpleNamespace(root=tmp_path, smoke_only=verified, cells=profile["cells"])
    summary = dc.summarize(list(dc.measure(args)))
    assert summary["status"] == expected
    assert calls[0][1] == calls[1][1] == calls[2][1]
    assert not list(tmp_path.iterdir())


def scan_records():
    data = list(run(prefixes=(96,)))
    data[0].update(schema=dc.cal.SCHEMA, tier="disk", seed=0)
    rival = dc.cal.boundary((128, 96, 1), 0.8, dc.DEFAULT, 16)
    for rep in range(1, 7):
        seed = len(data) - 1
        paths = {
            m: sample(m, rival if m == "gpu" else 96, f"{seed}-{m}") for m in dc.MODES
        }
        paths["gpu"]["rows"][0]["ttft"] = 11
        data.append(dict(seed=seed, phase="boundary", round=rep, paths=paths))
    return data


def test_scan_checks_storage_even_on_boundary():
    records = scan_records()
    row = dc.summarize(records)["results"][0]
    assert row["disk_credit"] == pytest.approx(0.8)
    assert row["boundary"]["gain_ci95_ms"] == [4, 4]
    assert row["boundary"]["strict_flips"] == 6
    assert row["boundary"]["gpu_prefixes"] == [48]
    records[-1]["paths"]["disk"]["reads"][0]["read_bytes"] = 0
    stopped = dc.summarize(records)
    assert stopped["status"] == "functional_only" and stopped["disk_credit"] is None


def test_scan_rejects_dropped_probes_and_unsupported_format():
    records = scan_records()
    with pytest.raises(ValueError, match="incomplete"):
        dc.summarize(records[:-6])
    records[0]["schema"] = "unknown"
    with pytest.raises(ValueError, match="incompatible"):
        dc.summarize(records)


def test_scan_skips_untrustworthy_fit():
    records = scan_records()
    records[2]["paths"]["disk"]["rows"][0]["token"] = 77
    row = dc.summarize(records[:-6])["results"][0]
    assert row["status"] == "invalid_outputs" and row["disk_credit"] is None
    with pytest.raises(ValueError, match="trailing"):
        dc.summarize(records)


def test_profiled_disk_report_and_storage_veto():
    from pathlib import Path

    records = scan_records()
    demo = json.loads((Path(dc.__file__).parent / "profiles/demo.json").read_text())
    demo["workload"].update(input_lengths=[128], prefix_tokens=[96], seed=0)
    header = records[0]
    header.update(
        deployment=demo,
        model=demo["engine"]["model"],
        revision=demo["engine"]["revision"],
        block_size=16,
        dtype="float16",
        gpu_blocks=1024,
        cpu_budget_bytes=4 * 2**30,
        hardware="mock",
        effective=dict(
            spec="TieringOffloadingSpec",
            engine=demo["engine"],
            offloading=demo["offloading"],
            gpu_blocks=1024,
        ),
    )
    result = dc.summarize(records)
    row = result["results"][0]
    assert (
        row["action"] == "CANDIDATE_FOR_REPLAY"
        and row["current"]["weight"] == dc.DEFAULT
    )
    assert "--kv-penalty-disk 0.8" in dc.host.operator.describe(result)
    records[-1]["paths"]["disk"]["reads"][0]["read_bytes"] = 0
    stopped = dc.summarize(records)
    assert stopped["status"] == "functional_only" and "results" not in stopped
    assert "Functional evidence only" in dc.host.operator.describe(stopped)


def test_disk_preflight_requires_no_gpu_or_mount(tmp_path, monkeypatch, capsys):
    from pathlib import Path

    profile = Path(dc.__file__).parent / "profiles/deployment.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "disk_credit",
            "scan",
            str(tmp_path / "raw"),
            "--profile",
            str(profile),
            "--root",
            str(tmp_path / "scratch"),
            "--preflight",
        ],
    )
    dc.main()
    assert json.loads(capsys.readouterr().out)["cells"][-1] == [2048, 1536, 4]
    assert not list(tmp_path.iterdir())

"""Operator profile validation, configuration readback and CPU-only replay."""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.python.e2e.perf.router_policy import host_credit as host
from tests.python.e2e.perf.router_policy import tier_profile as op
from tests.python.unit.test_tier_calibration import capture

pytestmark = [pytest.mark.ready, pytest.mark.cpu]
ROOT = Path(host.__file__).parent


def profile(name="deployment"):
    return json.loads((ROOT / "profiles" / f"{name}.json").read_text())


@pytest.mark.parametrize("name", ["demo", "deployment"])
def test_cpu_preflight(name, tmp_path):
    raw = tmp_path / "sample.jsonl"
    out = subprocess.check_output(
        [
            sys.executable,
            "-S",
            host.__file__,
            "scan",
            str(raw),
            "--profile",
            str(ROOT / "profiles" / f"{name}.json"),
            "--preflight",
        ]
    )
    result = json.loads(out)
    assert len(result["cells"]) == 6
    assert result["deployment"] == profile(name)
    assert not list(tmp_path.iterdir())


def test_scan_load_does_not_resize_engine():
    p = profile()
    assert op.plan(p) == [(2048, k, c) for k in (512, 1024, 1536) for c in (1, 4)]
    before = op.engine_args(p)
    p["workload"].update(concurrency=[1], input_lengths=[1024, 2048])
    assert op.plan(p)[0] == (1024, 512, 1)
    assert op.engine_args(p) == before
    assert before["max_num_seqs"] == 8 and before["max_model_len"] == 4096
    assert before["kv_offloading_size"] == 8
    assert before["kv_cache_memory_bytes"] == 2**31


@pytest.mark.parametrize(
    "group,key,value",
    [
        ("engine", "dtype", "bfloat16"),
        ("engine", "tensor_parallel_size", 2),
        ("engine", "block_size", 32),
        ("engine", "enforce_eager", False),
        ("engine", "kv_cache_memory_bytes", 0),
        ("engine", "max_model_len", 2048),
        ("engine", "max_num_seqs", 3),
        ("engine", "max_num_batched_tokens", 4),
        ("engine", "unknown", True),
        ("offloading", "backend", "lmcache"),
        ("offloading", "blocks_per_chunk", 0),
        ("offloading", "cpu_kv_bytes", -1),
        ("workload", "concurrency", []),
        ("workload", "input_lengths", [512]),
        ("workload", "prefix_tokens", [513]),
        ("workload", "repeats", True),
        ("workload", "seed", -1),
        ("router", "host_credit", float("nan")),
        ("router", "disk_credit", 1.01),
    ],
)
def test_invalid_deployment(group, key, value):
    p = profile()
    p[group][key] = value
    with pytest.raises(ValueError):
        op.plan(p)


def test_no_silent_override(tmp_path):
    cmd = [
        sys.executable,
        host.__file__,
        "scan",
        str(tmp_path / "capture"),
        "--profile",
        str(ROOT / "profiles/deployment.json"),
        "--concurrency",
        "1",
    ]
    result = subprocess.run(cmd, text=True, capture_output=True)
    assert result.returncode and "do not mix" in result.stderr
    assert not list(tmp_path.iterdir())


def test_effective_config_and_capacity():
    p = profile()
    model = SimpleNamespace(
        **p["engine"],
        is_hybrid=False,
        use_mla=False,
        get_sliding_window=lambda: None,
        quantization=None,
    )
    cache = SimpleNamespace(
        **p["engine"],
        num_gpu_blocks=1024,
        cache_dtype="auto",
        kv_offloading_backend="native",
    )
    cfg = SimpleNamespace(
        model_config=model,
        parallel_config=model,
        cache_config=cache,
        scheduler_config=SimpleNamespace(**p["engine"]),
    )
    spec = type("CPUOffloadingSpec", (), {})()
    spec.extra_config = {"cpu_bytes_to_use": 8 * 2**30}
    spec.blocks_per_chunk = 16
    spec.num_chunks = 512
    spec.kv_bytes_per_chunk = 2**24

    def read():
        return op.readback(cfg, spec, p, op.plan(p), "cpu")

    assert read()["cpu_chunks"] == 512
    cfg.scheduler_config.max_num_seqs = 4
    with pytest.raises(ValueError, match="max_num_seqs"):
        read()
    cfg.scheduler_config.max_num_seqs = 8
    cache.num_gpu_blocks = 512
    with pytest.raises(ValueError, match="GPU block"):
        read()
    cache.num_gpu_blocks = 1024
    spec.num_chunks = 1
    with pytest.raises(ValueError, match="CPU chunk"):
        read()
    cache.cache_dtype = "fp8"
    with pytest.raises(ValueError, match="FP16"):
        read()


def with_profile(records, p):
    header = records[0]
    header.update(
        deployment=p,
        model=p["engine"]["model"],
        revision=p["engine"]["revision"],
        hardware="mock",
        effective=dict(
            engine=p["engine"].copy(),
            offloading=p["offloading"].copy(),
            spec="CPUOffloadingSpec",
            gpu_blocks=header["gpu_blocks"],
        ),
    )
    return records


def test_files_and_replay(tmp_path, monkeypatch, capsys):
    data = capture()
    p = profile("demo")
    p["workload"].update(input_lengths=[512], prefix_tokens=[256], seed=50)
    path = tmp_path / "run.jsonl"
    conf = tmp_path / "example.json"
    conf.write_text(json.dumps(p))
    monkeypatch.setattr(
        sys, "argv", ["host_credit", "scan", str(path), "--profile", str(conf)]
    )
    monkeypatch.setattr(host, "scan", lambda args: iter(with_profile(data, p)))
    host.main()
    text = Path(str(path) + ".txt").read_text()
    assert text in capsys.readouterr().out
    assert "CANDIDATE_FOR_REPLAY" in text and "--kv-penalty-host 0.4" in text
    saved = json.loads(Path(str(path) + ".json").read_text())
    assert saved == json.loads(
        subprocess.check_output([sys.executable, host.__file__, "summarize", str(path)])
    )
    data[0]["effective"]["engine"]["max_model_len"] = 999
    with pytest.raises(ValueError, match="differs"):
        host.summarize(data)


def test_current_credit_controls_schedule_and_verdict():
    p = profile("demo")
    p["workload"].update(input_lengths=[512], prefix_tokens=[256], seed=50)
    p["router"]["host_credit"] = 0.4
    # Equal scores have no strict boundary. A replay against 0.8 needs six more trials.
    data = with_profile(capture()[:-6], p)
    report = host.summarize(data)
    assert report["current_credit"] == 0.4 and report["router_default"] == 0.8
    row = report["results"][0]
    assert row["holdout"]["current"]["weight"] == 0.4
    assert row["action"] == "KEEP_CURRENT" and row["cpu_credit"] is None
    assert "no_strict_split" == row["reason"]
    data[-1]["paths"]["cpu"]["rows"][0]["token"] = 0
    assert host.summarize(data)["results"][0]["action"] == "INVALID"


def test_device_prefix_granularity_is_independent_of_offload_chunks():
    p = profile()
    header = dict(deployment=p, cells=[(2048, 1024, 1)], blocks_per_chunk=16, repeats=3)
    assert host.cal.gpu_step(header) == 16
    assert (
        host.cal.boundary(header["cells"][0], 0.99, 0.8, host.cal.gpu_step(header))
        == 912
    )
    del header["deployment"]
    assert host.cal.gpu_step(header) == 256
    assert (
        host.cal.boundary(header["cells"][0], 0.99, 0.8, host.cal.gpu_step(header))
        is None
    )


def test_smoke_and_noisy_results_have_no_candidate():
    p = profile("demo")
    p["workload"].update(input_lengths=[512], prefix_tokens=[256], seed=50)
    data = with_profile(capture(gpu=15), p)
    report = host.summarize(data)
    assert report["results"][0]["action"] == "INSUFFICIENT_EVIDENCE"
    assert "Isolated replay only:" not in op.describe(report)
    data[0]["smoke_only"] = True
    report = host.summarize(data[:2])
    assert report["status"] == "smoke_passed" and "results" not in report
    assert "No estimate" in op.describe(report)

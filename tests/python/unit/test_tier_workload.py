"""Cost preview, workload replay and opt-in AgentBench integration on CPU."""

import json
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.python.e2e.perf.router_policy import (
    calibrate,
    host_credit,
    stack_launcher,
    tier_profile,
    tier_replay,
)
from tests.python.unit.test_tier_calibration import capture
from tests.python.unit.test_tier_profile import ROOT, profile, with_profile

pytestmark = [pytest.mark.ready, pytest.mark.cpu]


def command(*args):
    return [sys.executable, "-S", calibrate.__file__, *args]


def mix():
    return json.loads((ROOT / "profiles/traffic.json").read_text())


def test_grid_overrides_preserve_limits():
    result = json.loads(
        subprocess.check_output(
            command(
                "check",
                "--profile",
                ROOT / "profiles/deployment.json",
                "--input-lengths",
                "1024",
                "2048",
                "--hit-ratios",
                "0.51",
                "0.75",
                "--concurrency",
                "1",
                "4",
                "--repeats",
                "2",
                "--tiers",
                "host",
                "disk",
            )
        )
    )
    assert result["deployment"]["engine"] == profile()["engine"]
    assert len(result["matrix"]) == 8
    assert result["matrix"][0]["effective_hit_ratio"] == 0.5
    assert result["cost_if_completed"]["host"]["timed_requests"] == [243, 363]
    assert result["cost_if_completed"]["disk"]["timed_requests"] == [243, 364]


def test_selected_combinations_and_subprocess_isolation(tmp_path, monkeypatch):
    output = tmp_path / "out"
    argv = [
        "calibrate.py",
        "run",
        "--profile",
        str(ROOT / "profiles/deployment.json"),
        "--workload",
        str(ROOT / "profiles/traffic.json"),
        "--out",
        str(output),
        "--root",
        str(tmp_path),
        "--tiers",
        "host",
        "disk",
        "--smoke-only",
    ]
    calls = []
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(
        calibrate.shutil, "disk_usage", lambda _: SimpleNamespace(free=10 * 2**30)
    )
    monkeypatch.setattr(subprocess, "run", lambda cmd, check: calls.append(cmd))
    calibrate.main()
    assert [call[1].name for call in calls] == ["host_credit.py", "disk_credit.py"]
    assert "--root" not in calls[0] and "--root" in calls[1]
    assert all("--smoke-only" in call for call in calls)
    assert calibrate.load(output / "resolved.json")["workload"] == mix()
    plan = calibrate.load(output / "plan.json")
    assert [r["name"] for r in plan["matrix"]] == ["short", "burst"]
    assert plan["cost_if_completed"]["disk"]["timed_requests"] == [3, 4]
    with pytest.raises(SystemExit):
        calibrate.main()
    assert len(calls) == 2


@pytest.mark.parametrize(
    "change",
    [
        {"weight": 0.4},
        {"weight": float("nan")},
        {"name": "burst"},
        {"name": ""},
        {"input_tokens": 4096},
        {"concurrency": 9},
        {"prefix_tokens": 512},
        {"cached_ratio": 0},
        {"cached_ratio": 1},
        {"cached_ratio": 0.2},
        {"cached_ratio": True},
        {"unused": 5},
    ],
)
def test_scenario_rejections(change):
    p = profile()
    p["workload"] = mix()
    p["workload"]["scenarios"][0].update(change)
    with pytest.raises(ValueError):
        tier_profile.plan(p)


@pytest.mark.parametrize(
    "update",
    [
        {"hit_ratios": [0.5, 0.52]},
        {"hit_ratios": []},
        {"hit_ratios": [0.5], "prefix_tokens": [1024]},
        {"scenarios": []},
    ],
)
def test_ambiguous_or_duplicate_grid(update):
    p = profile()
    p["workload"].update(update)
    with pytest.raises(ValueError):
        tier_profile.plan(p)


def scenario():
    return dict(
        name="example", input_tokens=512, cached_ratio=0.5, concurrency=1, weight=1
    )


def sample(named=True):
    p = profile("demo")
    workload = (
        dict(scenarios=[scenario()])
        if named
        else dict(input_lengths=[512], prefix_tokens=[256], concurrency=[1])
    )
    p["workload"] = dict(**workload, seed=50, repeats=6)
    return with_profile(capture(), p)


def test_traffic_replay(tmp_path):
    report = host_credit.summarize(sample())
    assert report["results"][0]["action"] == "CANDIDATE_FOR_REPLAY"
    traffic = report["traffic"]
    assert traffic["coverage"] == 1 and traffic["action"] == "KEEP_CURRENT"
    assert traffic["candidates"] == [0.4]
    rows = {row["credit"]: row for row in traffic["comparisons"]}
    assert rows[0.8]["gain_ms"] == 0
    assert rows[0.4]["gain_ms"] == pytest.approx(
        report["results"][0]["holdout"]["gain_ms"]
    )
    raw = tmp_path / "grid.jsonl"
    raw.write_text("".join(json.dumps(r) + "\n" for r in sample(False)))
    source = raw.read_bytes()
    assert (
        calibrate.read_capture(raw, {"scenarios": [scenario()]})["traffic"] == traffic
    )
    assert raw.read_bytes() == source
    with pytest.raises(ValueError, match="unmeasured"):
        calibrate.read_capture(
            raw, {"scenarios": [dict(scenario(), input_tokens=1024)]}
        )
    data = sample()
    data[-1]["paths"]["gpu"]["rows"][0]["token"] = 43
    incomplete = host_credit.summarize(data)["traffic"]
    assert incomplete["reason"] == "incomplete_coverage"
    assert incomplete["coverage"] == 0 and not incomplete["comparisons"]


def test_traffic_evaluates_each_weight_on_the_whole_mix():
    p = profile()
    p["workload"] = mix()
    a, b = tier_profile.plan(p)

    def trial(cell, ms):
        n, prefix, _ = cell
        return dict(
            cpu=dict(length=n, prefix=prefix, rows=[dict(ttft=ms)]),
            gpu=dict(prefix=prefix // 2, rows=[dict(ttft=10)]),
        )

    groups = {a: dict(holdout=[trial(a, 15)]), b: dict(holdout=[trial(b, 5)])}
    report = dict(
        deployment=p,
        tier="cpu",
        results=[
            dict(cell=c, status="verified", cpu_credit=v) for c, v in [(a, 0), (b, 1)]
        ],
    )
    tier_profile.traffic_summary(report, groups)
    traffic = report["traffic"]
    assert traffic["reason"] == "conflicting_candidates"
    zero = traffic["comparisons"][0]
    assert zero["gain_ms"] == pytest.approx(2)
    assert zero["faster_share"] == 0.7 and zero["slower_share"] == 0.3
    assert zero["worst_strict_loss_ms"] == 5
    report["results"][1]["status"] = "invalid_outputs"
    tier_profile.traffic_summary(report, groups)
    assert report["traffic"]["coverage"] == 0.7 and not report["traffic"]["comparisons"]


@pytest.mark.parametrize("disk", [False, True])
def test_agentbench_arms_preserve_profile_and_isolate_files(tmp_path, disk):
    args = SimpleNamespace(
        trace=ROOT / "profiles/short-trace.jsonl",
        sessions=4,
        requests=8,
        clients=[1, 4],
        workers=2,
        root=tmp_path,
        ttft_slo_ms=300,
        out=tmp_path / "out",
        execute=False,
    )
    report = host_credit.summarize(sample())
    key = "kv_penalty_disk" if disk else "kv_penalty_host"
    if disk:
        report.update(tier="disk", current_credit=0.3)
        report["results"][0]["disk_credit"] = 0.4
    tier_replay.prepare(report, args)
    manifest = calibrate.load(args.out / "manifest.json")
    arms = [calibrate.load(args.out / name) for name in manifest["case_files"]]
    assert [arm["router_params"][key] for arm in arms] == [
        report["current_credit"],
        0,
        1,
        0.4,
    ]
    assert all(
        arm["runtime"] == arms[0]["runtime"] and arm["workers"] == arms[0]["workers"]
        for arm in arms
    )
    worker = arms[0]["workers"]["per_worker"]
    ports = {
        name: [20000 + i * 10, 20001 + i * 10]
        for i, name in enumerate(("http", "grpc", "handshake", "kv_pub", "kv_replay"))
    }
    case = SimpleNamespace(
        per_worker=worker,
        prefill_count=0,
        vllm_rs="vllm-rs",
        model="x",
        served_model_name="x",
    )
    roots = []
    with ExitStack() as stack:
        run = SimpleNamespace(case=case, ports=ports, port_leases=stack)
        for idx in (0, 1):
            cmd = stack_launcher.engine_command(run, idx)
            assert "--enforce-eager" in cmd and "--enable-chunked-prefill" in cmd
            opts = json.loads(cmd[cmd.index("--kv-transfer-config") + 1])[
                "kv_connector_extra_config"
            ]
            assert opts["blocks_per_chunk"] == 1 and opts["self_describing_kv_events"]
            if disk:
                assert opts["spec_name"] == "TieringOffloadingSpec"
                fs = opts["secondary_tiers"][0]
                assert fs["enable_kv_events"]
                roots.append(Path(fs["root_dir"]))
            else:
                assert opts["spec_name"] == "CPUOffloadingSpec"
        if disk:
            assert roots[0] != roots[1] and all(p.is_dir() for p in roots)
    assert all(not p.exists() for p in roots)
    assert args.trace.is_file()


def test_replay_goodput_requires_complete_rows(tmp_path):
    stats = dict(
        ok=True,
        worker_requests=[1, 1],
        prefill={},
        throughput_tok_s=42,
        ttft_s={},
        success=2,
        makespan_seconds=2,
    )
    (tmp_path / "calibration.json").write_text(json.dumps(stats))
    (tmp_path / "result").mkdir()
    raw = tmp_path / "result/requests.jsonl"
    lines = [
        json.dumps(
            dict(
                status="success",
                ttft_seconds=t,
                started_at="2026-01-01T00:00:00",
                finished_at="2026-01-01T00:00:02",
            )
        )
        for t in (0.15, 0.4)
    ]
    raw.write_text("\n".join(lines))
    assert tier_replay.metrics(tmp_path, 150)["goodput_req_s"] == 0.5
    raw.write_text(lines[0])
    with pytest.raises(ValueError, match="incomplete"):
        tier_replay.metrics(tmp_path, 150)


def test_replay_rejects_long_trace_or_missing_requests_before_allocating(tmp_path):
    args = SimpleNamespace(
        trace=ROOT / "data/tracelab-ci-uniform-28.jsonl",
        sessions=8,
        requests=28,
        clients=[1, 4],
        workers=2,
        root=tmp_path,
        ttft_slo_ms=300,
        out=tmp_path / "out",
        execute=True,
    )
    report = host_credit.summarize(sample())
    with pytest.raises(ValueError, match="max_model_len"):
        tier_replay.prepare(report, args)
    args.trace = ROOT / "profiles/short-trace.jsonl"
    with pytest.raises(ValueError, match="inventory"):
        tier_replay.prepare(report, args)
    assert not args.out.exists()


def test_replay_execute_keeps_inventory_and_never_grants_rollout(tmp_path, monkeypatch):
    from tests.python.e2e.perf.router_policy import case_loader

    args = SimpleNamespace(
        trace=ROOT / "profiles/short-trace.jsonl",
        sessions=4,
        requests=8,
        clients=[1, 4],
        workers=2,
        root=tmp_path,
        ttft_slo_ms=None,
        out=tmp_path / "out",
        execute=True,
    )
    monkeypatch.delenv("MODEL", raising=False)
    monkeypatch.delenv("VLLM_ROUTER_MODEL", raising=False)
    monkeypatch.setattr(case_loader, "_vllm_rs_bin", lambda: "vllm-rs")
    monkeypatch.setattr(
        case_loader, "packaged_replay_agentx_yaml", lambda kind: tmp_path / "stub.yaml"
    )
    runs = []

    def record(case, *, replay_validator, out_dir):
        assert replay_validator.keywords["expected_inventory"] == (4, 8)
        assert case.per_worker["revision"] == profile("demo")["engine"]["revision"]
        runs.append((case.concurrency, case.router["kv_penalty_host"]))
        out_dir.mkdir()
        stats = dict(
            ok=True, ttft_s={}, throughput_tok_s=10, worker_requests=[4, 4], prefill={}
        )
        (out_dir / "calibration.json").write_text(json.dumps(stats))

    monkeypatch.setattr(stack_launcher, "run_router_policy_cell", record)
    tier_replay.prepare(host_credit.summarize(sample()), args)
    assert runs == [(c, w) for c in (1, 4) for w in (0.8, 0, 1, 0.4)]
    result = calibrate.load(args.out / "comparison.json")
    assert result["status"] == "REVIEW_REQUIRED" and len(result["arms"]) == 8


def test_no_gpu_owner_started_before_disk_root_validation(tmp_path, monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "calibrate.py",
            "run",
            "--profile",
            str(ROOT / "profiles/deployment.json"),
            "--tiers",
            "host",
            "disk",
            "--out",
            str(tmp_path / "run"),
        ],
    )
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **kw: pytest.fail("unexpected launch")
    )
    with pytest.raises(SystemExit):
        calibrate.main()
    assert not (tmp_path / "run").exists()


def test_shared_memory_preview_and_worker_count(monkeypatch, capsys):
    monkeypatch.setattr(Path, "is_dir", lambda self: True)
    monkeypatch.setattr(
        calibrate.shutil, "disk_usage", lambda _: SimpleNamespace(free=5752 * 2**20)
    )
    p = profile()
    calibrate.shared_memory(p, launching=False)
    assert "5752 MiB" in capsys.readouterr().err
    with pytest.raises(ValueError, match="8192 MiB"):
        calibrate.shared_memory(p, launching=True)
    p["offloading"]["cpu_kv_bytes"] = 4 * 2**30
    calibrate.shared_memory(p, launching=True)
    with pytest.raises(ValueError, match="8192 MiB"):
        calibrate.shared_memory(p, launching=True, workers=2)

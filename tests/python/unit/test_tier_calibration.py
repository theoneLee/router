"""Offline calibration tests, including fresh decisions in the strict split."""

from types import SimpleNamespace

import pytest

from tests.python.e2e.perf.router_policy import host_credit as host
from tests.python.e2e.perf.router_policy import tier_calibration as cal

pytestmark = [pytest.mark.ready, pytest.mark.cpu]


def capture(*, gpu=5, cpu=11, prefix=256, seed=50):
    args = SimpleNamespace(cells=[(512, prefix, 1)], smoke_only=False, seed=seed)
    config = SimpleNamespace(
        cache_config=SimpleNamespace(num_gpu_blocks=1000),
        model_config=SimpleNamespace(get_vocab_size=lambda: 100),
    )
    llm = SimpleNamespace(llm_engine=SimpleNamespace(vllm_config=config))
    profile = dict(
        num_cells=1, repeats=6, vllm="0.35.0", kv_bpt=128, blocks_per_chunk=1
    )
    inputs = {}

    def path(prompts, mode, p, salt):
        group = salt.rsplit("-", 1)[0]
        assert inputs.setdefault(group, prompts) == prompts
        hit = 0 if mode == "cold" else p
        ms = dict(cold=15, gpu=gpu if p == prefix else 13 if p == 64 else 9, cpu=cpu)[
            mode
        ]
        return dict(
            mode=mode,
            length=512,
            prefix=p,
            concurrency=1,
            salt=salt,
            blocks_per_chunk=1,
            kv_bpt=128,
            seconds=0.02,
            io=dict(gpu_seconds=0.001 if mode == "cpu" else 0),
            counters=dict(
                prefix_cache_hits=p if mode == "gpu" else 0,
                external_prefix_cache_hits=p if mode == "cpu" else 0,
                kv_offload_load_bytes=p * 128 if mode == "cpu" else 0,
            ),
            rows=[dict(cached=hit, ttft=ms, preemptions=0, token=99)],
        )

    data = list(
        host.capture(args, llm, profile, "cpu", host.DEFAULT, host.check_host, path)
    )
    assert (
        len({tuple(p[0]["prompt_token_ids"]) for p in inputs.values()}) == len(data) - 1
    )
    return data


def report(data):
    return host.summarize(data)["results"][0]


def test_fixed_length_scan_and_strict_split():
    data = capture()
    row = report(data)
    assert row["cpu_credit"] == pytest.approx(0.4)
    assert row["credited_tokens"] == [204, 102]
    assert row["holdout"]["gpu_prefixes"] == [64, 128, 192]
    assert row["boundary"]["gpu_prefixes"] == [144]
    assert row["boundary"]["strict_flips"] == 6
    assert row["boundary"]["gain_ci95_ms"] == [2, 2]
    assert row["cpu"]["gpu_load_bytes"] == 32768
    assert row["cpu"]["requests_per_second"] == 50
    assert [t["seed"] for t in data[1:]] == list(range(50, 69))


def test_holdout_never_fits_weight_and_target_cannot_rescue_a_loss():
    data = capture()
    for r in data:
        if r.get("phase") == "holdout":
            r["paths"]["gpu"]["rows"][0]["ttft"] = 19
    row = report(data)
    assert row["cpu_credit"] is None
    assert row["savings_ratio"] == 0.4 and row["boundary"]["gain_ms"] == 2
    assert row["holdout"]["gain_ms"] < 0


def test_boundary_regression_vetoes_broad_win():
    data = capture()
    for r in data[-6:]:
        r["paths"]["cpu"]["rows"][0]["ttft"] = 4
    row = report(data)
    assert row["cpu_credit"] is None and row["holdout"]["gain_ms"] > 0
    assert row["boundary"]["gain_ci95_ms"] == [-5, -5]


@pytest.mark.parametrize(
    "mode", ["counter", "seconds", "shape", "seed", "partial", "trailing"]
)
def test_corrupt_boundary_is_rejected(mode):
    data = capture()
    last = data[-1]
    if mode == "counter":
        last["paths"]["cpu"]["counters"]["kv_offload_load_bytes"] += 1
    elif mode == "seconds":
        last["paths"]["cpu"]["io"]["gpu_seconds"] = 0
    elif mode == "shape":
        last["paths"]["gpu"]["prefix"] += 16
    elif mode == "seed":
        last["seed"] -= 1
    elif mode == "partial":
        data.pop()
    else:
        data.append(last)
    with pytest.raises(ValueError):
        report(data)


def test_mismatch_invalidates_whole_cell():
    data = capture()
    data[-1]["paths"]["cpu"]["rows"][0]["token"] = 0
    row = report(data)
    assert row["status"] == "invalid_outputs" and "savings_ratio" not in row
    with pytest.raises(ValueError, match="first-token"):
        host.summarize(data, strict_tokens=True)


@pytest.mark.parametrize(
    "options,reason",
    [
        (dict(gpu=14), "unstable_gpu_savings"),
        (dict(cpu=7), "no_strict_split"),
        (dict(prefix=32, cpu=9), "no_strict_split"),
    ],
)
def test_no_boundary_evidence(options, reason):
    data = capture(**options)
    row = report(data)
    assert len(data) == 14 and row["cpu_credit"] is None and row["reason"] == reason


def test_round_before_comparing_and_exclude_ties():
    assert cal.credited(2048, 1024, 0.3) == 307
    assert cal.boundary((2048, 1024, 1), 0.44397, 0.3, 16) == 384
    assert cal.boundary((2048, 1024, 1), 0.3, 0.44397, 16) == 384
    assert cal.boundary((512, 128, 1), 0.5, 0.625, 16) is None
    assert cal.boundary((512, 128, 1), 0.5, 0.64, 16) == 80
    assert cal.decision(capture()[8]["paths"], "cpu", 0.25) == (0.5, 1)


@pytest.mark.parametrize(
    "points,status,bracket",
    [
        ([-1, 0, 2, 3], "bracketed", [64, 192]),
        ([-1, 1, 0, 2, 3], "bracketed", [64, 256]),
        ([1, -1, 2, 3], "non_monotonic", None),
        ([1, 1, 1, 1], "no_lower_loss", None),
        ([-1, -1, 0, 1], "no_sustained_win", None),
    ],
)
def test_crossings(points, status, bracket):
    rows = [
        dict(
            cell=(512, i * 64, 1),
            status="verified",
            rounds=6,
            cpu_saved_ci95=[x - 0.1, x + 0.1],
        )
        for i, x in enumerate(points, 1)
    ]
    rows.append(dict(cell=(512, 64, 4), status="invalid_outputs", rounds=6))
    a, b = cal.crossings(rows, "cpu")
    assert (a["status"], a["bracket_tokens"]) == (status, bracket)
    assert b["points"] == [(64, "unknown")]


@pytest.mark.parametrize("prefix", [[64, 64], [17], [0], [512], [16]])
def test_grid_before_worker_start(prefix):
    args = SimpleNamespace(
        seed=1,
        lengths=[512],
        prefix_tokens=prefix,
        blocks_per_chunk=1,
        repeats=6,
        concurrency=[1, 4],
    )
    with pytest.raises(ValueError):
        cal.scan_cells(args)


def test_matrix_changes_recompute_the_expected_boundary():
    data = capture()
    for trial in data[2:8]:
        trial["paths"]["cpu"]["rows"][0]["ttft"] = 13
    with pytest.raises(ValueError, match="shape"):
        report(data)


def test_smoke_only_never_reports_savings():
    header, smoke, *_ = capture()
    header["smoke_only"] = True
    result = host.summarize([header, smoke])
    assert result["status"] == "smoke_passed"
    assert result["cpu_credit"] is None and "results" not in result


def test_negative_seed_can_repeat_training_prompts():
    with pytest.raises(ValueError, match="nonnegative seed"):
        capture(seed=-4)

"""Host-credit evidence checks without importing vLLM or allocating a GPU."""

import json
import sys
from types import SimpleNamespace

import pytest

from tests.python.e2e.perf.router_policy import host_credit as hc

pytestmark = [pytest.mark.ready, pytest.mark.cpu]


def trial(seed=1, times=(15, 5, 7)):
    for mode, ms in zip(("cold", "gpu", "cpu"), times):
        gpu = 16 if mode == "gpu" else 0
        host = 16 if mode == "cpu" else 0
        yield dict(
            model="dense",
            hardware="test",
            phase="matrix",
            seed=seed,
            mode=mode,
            length=64,
            prefix=16,
            concurrency=2,
            kv_bpt=128,
            counters=dict(
                prefix_cache_hits=2 * gpu,
                external_prefix_cache_hits=2 * host,
                kv_offload_load_bytes=2 * host * 128,
            ),
            rows=[
                dict(cached=gpu + host, preemptions=0, ttft=ms + d, token=i)
                for i, d in enumerate((-1, 1))
            ],
        )


def test_pairs_by_seed_and_weights_time_savings():
    first = list(trial())
    second = list(trial(2, (20, 15, 22)))
    warmup = dict(first[0], phase="warmup")
    data = [warmup, *reversed(second), *first]
    (result,) = hc.summarize(data)["results"]
    assert result["rounds"] == 2
    assert result["cold_ms"] == 17.5
    assert result["host_load_bytes_per_burst"] == 4096
    # Savings are (8 - 2) / (10 + 5). Averaging the two ratios would give 0.2.
    assert result["savings_ratio"] == pytest.approx(0.4)
    assert result["first_token_mismatches"] == 0


@pytest.mark.parametrize(
    "times,ratio",
    [
        ((20, 10, 22), -0.2),
        ((20, 10, 5), 1.5),
        ((20, 20, 10), None),
        ((20, 21, 10), None),
    ],
)
def test_diagnostic_is_unclipped_and_needs_positive_device_savings(times, ratio):
    (result,) = hc.summarize(trial(times=times))["results"]
    assert result["savings_ratio"] == ratio


def test_report_or_reject_first_token_disagreement(tmp_path, monkeypatch, capsys):
    records = list(trial())
    records[2]["rows"][1]["token"] = 55
    path = tmp_path / "raw.jsonl"
    path.write_text("".join(json.dumps(b) + "\n" for b in records))
    argv = ["host_credit.py", "summarize", str(path)]
    monkeypatch.setattr("sys.argv", argv)
    hc.main()
    assert (
        json.loads(capsys.readouterr().out)["results"][0]["first_token_mismatches"] == 1
    )
    argv.append("--strict-tokens")
    with pytest.raises(SystemExit) as exc:
        hc.main()
    assert exc.value.code == 2
    assert "first-token disagreement for seed 1" in capsys.readouterr().err


@pytest.mark.parametrize(
    "mode,counter,value",
    [
        (0, "kv_offload_load_bytes", 1),
        (1, "prefix_cache_hits", 0),
        (2, "external_prefix_cache_hits", 31),
        (2, "kv_offload_load_bytes", 4095),
        (2, "prefix_cache_hits", 16),
    ],
)
def test_wrong_counter_delta(mode, counter, value):
    records = list(trial())
    records[mode]["counters"][counter] = value
    with pytest.raises(ValueError, match=counter):
        hc.summarize(records)


@pytest.mark.parametrize(
    "bad",
    [
        dict(cached=0),
        dict(preemptions=1),
        dict(ttft=0),
        dict(ttft=float("nan")),
        dict(gpu=16, host=0, computed=48),
    ],
)
def test_check_each_request(bad):
    records = list(trial())
    records[2]["rows"][1].update(bad)
    with pytest.raises(ValueError):
        hc.summarize(records)


def test_reject_partial_duplicate_and_cross_device_data():
    a, b, c = trial()
    for records in [
        [],
        [a, b],
        [a, b, c, c],
        [a, b, dict(c, seed=2)],
        [a, b, dict(c, hardware="other")],
        [a, b, dict(c, rows=c["rows"][:1])],
        [dict(r, repeats=2) for r in (a, b, c)],
        [dict(r, num_cells=2) for r in (a, b, c)],
    ]:
        with pytest.raises(ValueError):
            hc.summarize(records)


@pytest.mark.parametrize(
    "options,error",
    [
        ("--hit-percent 1", "a full chunk"),
        ("--blocks-per-chunk 4", "a full chunk"),
        ("--hit-percent 50 51", "duplicate case"),
        ("--repeats 0", "positive"),
    ],
)
def test_invalid_grid_before_engine_start(
    tmp_path, monkeypatch, capsys, options, error
):
    path = tmp_path / "run.jsonl"
    args = "--model tiny --revision pinned --lengths 64".split()
    monkeypatch.setattr(
        sys, "argv", ["probe", "measure", str(path), *args, *options.split()]
    )
    with pytest.raises(SystemExit):
        hc.main()
    assert error in capsys.readouterr().err
    assert not path.exists()


def test_warming_and_reset_isolate_each_path(tmp_path, monkeypatch, capsys):
    # An isolated worker with cumulative counters. A warmup deliberately
    # changes them to ensure the sample bounds exclude all preloading.
    counters = dict.fromkeys(hc.COUNTERS, 9)
    hits = {}
    history = []

    def reset(*, reset_connector):
        if reset_connector:
            hits.clear()
        else:
            assert hits["device"]
            hits["device"] = False
        return True

    def generate(inputs, sampling, use_tqdm):
        ids = [p["prompt_token_ids"] for p in inputs]
        if len(ids[0]) == 17:
            assert not hits
            hits.update(device=True, warm=ids)
            counters["kv_offload_load_bytes"] += 512
            return []
        if hits:
            assert hits["warm"] == [seq[:16] + [0] for seq in ids]
        history.append(ids)
        if hits.get("device"):
            counters["prefix_cache_hits"] += 32
        elif hits:
            counters["external_prefix_cache_hits"] += 32
            counters["kv_offload_load_bytes"] += 4096
        return [
            SimpleNamespace(
                num_cached_tokens=16 if hits else 0,
                metrics=SimpleNamespace(num_preemptions=0, first_token_latency=0.012),
                outputs=[SimpleNamespace(token_ids=[1])],
            )
            for _ in ids
        ]

    model = SimpleNamespace(
        get_vocab_size=lambda: 1000,
        get_num_layers=lambda parallel: 2,
        get_num_kv_heads=lambda parallel: 2,
        get_head_size=lambda: 8,
    )
    config = SimpleNamespace(
        model_config=model,
        parallel_config=None,
        kv_transfer_config=SimpleNamespace(kv_connector="OffloadingConnector"),
    )
    worker = SimpleNamespace(
        llm_engine=SimpleNamespace(vllm_config=config),
        reset_prefix_cache=reset,
        generate=generate,
        get_metrics=lambda: [
            SimpleNamespace(name=f"vllm:{k}", value=v) for k, v in counters.items()
        ],
    )
    cuda = SimpleNamespace(device_count=lambda: 1, get_device_name=lambda: "test")
    vllm = SimpleNamespace(
        __version__="test", LLM=lambda **kw: worker, SamplingParams=dict
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setenv("VLLM_USE_SIMPLE_KV_OFFLOAD", "0")
    path = tmp_path / "run.jsonl"
    args = (
        "--model tiny --revision pinned --lengths 64 "
        "--hit-percent 25 --concurrency 2 --repeats 1"
    )
    monkeypatch.setattr(sys, "argv", ["probe", "measure", str(path), *args.split()])
    hc.main()
    (result,) = json.loads(capsys.readouterr().out)["results"]
    assert result["rounds"] == 1
    assert result["host_load_bytes_per_burst"] == 4096
    raw = path.read_text()
    batches = list(map(json.loads, raw.splitlines()))
    assert [b["phase"] for b in batches] == ["warmup"] * 3 + ["matrix"] * 3
    assert {b["mode"] for b in batches} == {"cold", "cpu", "gpu"}
    assert all(r["ttft"] == 12 for b in batches for r in b["rows"])
    assert history[0] == history[1] == history[2]
    assert history[3] == history[4] == history[5] != history[0]
    assert history[0][0] != history[0][1]
    with pytest.raises(SystemExit):
        hc.main()
    assert path.read_text() == raw

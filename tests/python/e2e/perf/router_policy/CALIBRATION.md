# Calibrate a local KV credit

Use this procedure to decide whether a different credit deserves multi-worker
replay. Run it on an **idle, isolated worker** with the same accelerator,
CPU, memory placement and software as the deployment. The probe creates an
in-process engine and resets its caches between paths. It has no serving
endpoint or discovery client. Never run it inside a production process or
share a busy GPU with it.

## Quick start

Use a source checkout at the revision you are evaluating. These scripts live
under `tests/` and are not installed by the Router wheel. From the repository
root, use Python 3.11+ for offline work. The GPU run needs Linux, one CUDA GPU,
compatible drivers, network access to the pinned public model or a populated
model cache, and space for weights, KV budgets and runtime overhead.

```bash
D=tests/python/e2e/perf/router_policy
P="$D/profiles/demo.json"
python3 "$D/host_credit.py" scan demo.jsonl --profile "$P" --preflight
python3 -m venv .venv-tier
. .venv-tier/bin/activate
python -m pip install 'vllm==0.35.0'
CUDA_VISIBLE_DEVICES=0 python "$D/host_credit.py" scan smoke.jsonl --profile "$P" --smoke-only
CUDA_VISIBLE_DEVICES=0 python "$D/host_credit.py" scan demo.jsonl --profile "$P"
```

The CPU preflight prints the requested profile and the exact list of
`[input tokens, cached tokens, concurrency]` cells. It does not create files,
check free memory or load a model. The independent smoke command is optional.
Every full run starts with one smoke comparison. Use new output names on each
run. A smoke pass proves the paths work and supplies no credit estimate.

## Copy a deployment

Start with [deployment.json](profiles/deployment.json) for a second runnable
configuration. Copy the resolved settings from one worker and its Router.
Keep the resulting JSON under version control with your workload description
and Router revision. Do not include prompts, credentials or environment secrets.

| Source | Profile field | Second example |
| --- | --- | --- |
| vLLM model and `--revision` | `engine.model`, `engine.revision` | Qwen2.5-0.5B at a pinned commit |
| `--max-model-len`, `--max-num-seqs`, `--max-num-batched-tokens` | Same names with underscores under `engine` | 4096, 8, 8192 |
| `--kv-cache-memory-bytes` | `engine.kv_cache_memory_bytes` | 2147483648 bytes (2 GiB) |
| `--kv-offloading-size` in GiB | `offloading.cpu_kv_bytes` in bytes | 8 × 1073741824 |
| `--block-size` and connector extra config `blocks_per_chunk` | `engine.block_size` and `offloading.blocks_per_chunk` | 16 tokens × 16 blocks = 256 tokens per chunk |
| Router `--kv-penalty-host` and `--kv-penalty-disk` | `router.host_credit`, `router.disk_credit` | 0.6 and 0.5 are illustrative overrides |
| Representative input lengths and concurrent requests | `workload.input_lengths`, `workload.concurrency` | 2048 tokens at 1 and 4 requests |

The Router defaults are Host 0.8, External 0.6 and Disk 0.3. Copy the value
actually in use. Higher values credit more reusable tokens, despite the flag
name. Treat each profile as one deployment. If your worker infers its KV
budget from GPU utilization, first determine its actual cache capacity from
startup metrics. Match the resulting block count, not the percentage of VRAM.
The [existing launcher](stack_launcher.py) uses the same byte units for
`per_worker.kv_cache_memory_bytes` and `per_worker.cpu_kv_bytes`.

The v1 profile requires native offloading, single rank, dense full attention,
16-token blocks, FP16 weights and KV, eager execution, prefix caching and
chunked prefill. Other block sizes, BF16, FP8, graphs, hybrid models,
multi-GPU workers and arbitrary engine flags are outside this profile.
Reject unsupported deployments instead of silently converting them. The
reader rejects unknown keys. Record the final engine settings, including
offload mode, even if production supplies them through environment variables.

```bash
cp "$D/profiles/deployment.json" my-worker.json
# Edit the copy for your isolated worker, or leave it unchanged for the example.
python "$D/host_credit.py" scan host.jsonl --profile my-worker.json --preflight
CUDA_VISIBLE_DEVICES=0 python "$D/host_credit.py" scan host.jsonl --profile my-worker.json
cat host.jsonl.txt
python "$D/host_credit.py" summarize host.jsonl > replay.json
diff -u host.jsonl.json replay.json
```

Omit `workload.prefix_tokens` for an aligned ladder at each input length.
The example tests 512, 1024 and 1536 tokens. An explicit list applies to all
lengths. Every point must contain at least two chunks and leave an uncached
suffix. A competing GPU hit can end at any GPU block boundary. The engine
limits remain fixed across the sweep. Each request generates one token.
Use at least five repetitions for a ratio and more to narrow wide intervals.
Change the seed for an independent repeat. Do not mix a profile with legacy
model or workload flags.

To repeat the same workload, rerun the scan under a new output name.
An offline replay should reproduce the original summary exactly. Two live
runs can differ even with the same seeds. Keep both reports, including any
invalid cells. The 0.5B example produced occasional first-token disagreements
on a T4. The example tests the exclusion rule as well as the happy path.

For a same-model comparison with the demo, copy only its model and revision
into the second profile. This preserves the second worker's scheduler, KV
budgets, transfer granularity, workload and Router baseline.

```bash
python - "$D/profiles" <<'PYTHON'
import json
import sys
from pathlib import Path

profiles = Path(sys.argv[1])
example = json.loads((profiles / "deployment.json").read_text())
reference = json.loads((profiles / "demo.json").read_text())
for key in ("model", "revision"):
    example["engine"][key] = reference["engine"][key]
with open("matched.json", "x") as out:
    json.dump(example, out, indent=2)
PYTHON
CUDA_VISIBLE_DEVICES=0 python "$D/host_credit.py" scan matched-host.jsonl --profile matched.json
```

## Read the result

The JSONL header holds the requested `deployment`, measured `effective`
settings, GPU blocks, CPU chunks and bytes per chunk. Compare them with your
worker before interpreting timings. Keep the raw file, its `.json` summary,
`.txt` report and driver and hardware details together. The offline reader
rechecks the schedule and counters using only the Python standard library.

Example interpretation from a prior T4 scan with 2048 input tokens,
1024 cached tokens and one request follows.

```text
--kv-penalty-host | default 0.8 | current 0.8
Ratio 0.9999
holdout  | flips 0/6 | gain 0.00 ms
boundary | flips 6/6 | gain 64.76 ms (95% CI 58.20 to 70.91)
KEEP_CURRENT | No strict choice changes in the general holdout.
```

A large fitted ratio alone does not establish better choices. The tool tests
fresh general holdouts and fresh cases near the score boundary separately.
See [how the comparisons work](README.md#reading-a-scan) for the confidence
intervals and crossover rules.

| Result | Next step |
| --- | --- |
| `KEEP_CURRENT` | Keep the configured value. Check whether the report found no aligned split, no flips or no reliable gain. |
| `INSUFFICIENT_EVIDENCE` | Keep the value. Repeat with more samples or longer prefixes if GPU savings are too small. |
| `INVALID` | Exclude the cell. Inspect token disagreements and retry in isolation. Use `summarize --strict-tokens` for strict host replay. |
| `CANDIDATE_FOR_REPLAY` | Evaluate the printed flag on a separate Router and multiple workers with representative traffic. |

For example, if a cell qualified at 0.65, pass `--policy kv_aware
--kv-penalty-host 0.65` to the **test** Router alongside its existing worker
and KV event configuration. Compare with the current setting on the same
traffic. Confirm Host placement is visible to Router, then check actual
dispatch, TTFT tails, throughput and queueing before a manual change.
The experiment measures equal-load alternatives on one worker. It never
aggregates cells into a global recommendation or changes a serving process.

## Troubleshooting

- **Preflight failure.** Compare the offending field with the example. Keep
  concurrency within the sequence limit and leave room for an output token.
- **Effective settings differ or capacity is too small.** Check the actual
  model, engine version, connector and block counts. Use a smaller workload
  or a matching machine. Changing the engine creates a new profile.
- **Wrong cached count, load bytes, preemption or incomplete file.** Discard
  the affected run, check isolation and memory pressure and use a fresh name.
  A partial output is useful for debugging only.
- **No crossover.** Read the reported reason. A one-sided result cannot
  locate a crossover. Extend the ladder within the supported input length.

Recalibrate after changing model or revision, hardware or placement, vLLM,
KV layout, memory budget, scheduler limits, storage path, traffic mix or the
baseline credit. Preserve older profiles and results for comparison.

## Filesystem calibration

Use the **same JSON file** as the host scan. The disk entry point selects
`router.disk_credit` and stages `fs` through CPU with
`TieringOffloadingSpec` (two read and two write threads). The CPU budget
still matters. To repeat the same-model control, substitute `matched.json`
and a fresh capture name in the commands below. Choose a new scratch directory on the actual target mount,
separate from any serving cache. The path is a local argument, so the
profile is portable.

```bash
mkdir -p ./kv-scratch
python "$D/disk_credit.py" scan disk.jsonl --profile my-worker.json --root ./kv-scratch --preflight
CUDA_VISIBLE_DEVICES=0 python "$D/disk_credit.py" scan disk.jsonl --profile my-worker.json --root ./kv-scratch
cat disk.jsonl.txt
python "$D/disk_credit.py" summarize disk.jsonl > disk-replay.json
diff -u disk.jsonl.json disk-replay.json
```

CPU preflight checks the configuration. A full run additionally probes
`O_DIRECT` on the chosen mount before loading the model. It gates the matrix
on a verified restore with independent cache namespaces, file identity,
reader I/O, zero promotion failures and exact GPU load bytes. Buffered I/O
requires an evicted read and a hot control. A `functional_only` stop
suppresses all candidates. Check the mount, device type, page residency and
Linux per-thread I/O accounting before retrying. Virtual devices do not
prove a physical disk type. See [storage checks](README.md#what-constitutes-a-disk-restore).

For a qualifying cell, compare the reported `--kv-penalty-disk` value with
the configured baseline on isolated Routers. First confirm Router can see
Disk placement. A successful worker restore alone cannot establish this.

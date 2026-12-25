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
python3 "$D/calibrate.py" check --profile "$P"
python3 -m venv .venv-tier
. .venv-tier/bin/activate
python -m pip install 'vllm==0.35.0'
CUDA_VISIBLE_DEVICES=0 python "$D/calibrate.py" run --profile "$P" --out smoke --smoke-only
CUDA_VISIBLE_DEVICES=0 python "$D/calibrate.py" run --profile "$P" --out demo
python "$D/calibrate.py" report demo/host.jsonl
```

The CPU preflight prints the requested profile, resolved cells and lower and
upper bounds for timed requests and input tokens in a completed scan.
It checks local shared memory without creating files or loading a model.
GPU capacity is checked only after engine initialization. The independent smoke command is optional.
Every full run starts with one smoke comparison. Use new output names on each
run. A smoke pass proves the paths work and supplies no credit estimate.

### Check shared memory on the target machine

`check` warns on stderr if the local `/dev/shm` cannot accommodate the
configured CPU KV budget. A laptop preview can still generate the plan.
`run` and `replay --execute` require space for the configured budget of
each simultaneous worker before they launch. The check reserves no memory.
Actual chunk alignment and other allocations can change usage.

On a standard T4 runtime with 5,752 MiB free, vLLM requested 8,190 MiB
for the 8 GiB example. To reproduce a **separate** 4 GiB configuration,
create a new profile. Use the original on a matching worker when validating
an 8 GiB deployment.

```bash
python - "$D/profiles/deployment.json" <<'PYTHON'
import json, sys
with open(sys.argv[1]) as src:
    profile = json.load(src)
profile["offloading"]["cpu_kv_bytes"] = 4 * 2**30
with open("standard.json", "x") as out:
    json.dump(profile, out, indent=2)
PYTHON
```

## Choose representative traffic

Use per-worker prompt lengths after tokenization, **reusable prefix tokens**
and the number of requests arriving together. For example, if 70% of requests
are short and the rest arrive in pairs, start with [traffic.json](profiles/traffic.json).
Replace its illustrative counts and fractions with observations from a
representative period. Do not copy prompts into profiles. Session concurrency,
requests per second and the engine sequence limit are different quantities.

Keep the engine fixed and preview two ways to specify the workload.

```bash
P="$D/profiles/deployment.json"  # or P=standard.json for the smaller CPU budget
python "$D/calibrate.py" check --profile "$P" --tiers host disk \
  --input-lengths 1024 2048 --hit-ratios 0.5 0.75 --concurrency 1 4 --repeats 6
python "$D/calibrate.py" check --profile "$P" --tiers host disk \
  --workload "$D/profiles/traffic.json"
```

- **Explore a grid.** The first command produces eight cells. Specify
  `--prefix-tokens` for absolute lengths or omit both prefix options on
  the deployment example for an automatic ladder. An explicit prefix
  override replaces any prefix list in the profile.
- **Test a mix.** The second command runs only two combinations. Give
  each a unique name, input length, concurrency and positive request share
  summing to one across scenarios. Use either `cached_ratio` or
  `prefix_tokens` for each. Grid flags cannot expand named scenarios.
  `--repeats` and `--seed` apply to both modes. The workload file replaces
  the embedded workload, then explicit flags take precedence.
- Fractions are strictly between zero and one. They round down to whole
  offload chunks. A 0.51 hit fraction on 1,024 tokens at 256 tokens per
  chunk resolves to 512 tokens. Inspect `effective_hit_ratio`. Reject
  duplicate combinations, prefixes smaller than two chunks and inputs
  without a suffix. Allow one output token within `max_model_len`.
- For the mix example, a full Host scan times 111–165 requests and Disk
  times 111–166. Bounds include smoke, ordinary holdouts, any adaptive
  boundary tests and a possible buffered hot control. They exclude warmup,
  cache seeding and model startup. They do not predict runtime or billing.

Run both tiers sequentially on one idle GPU. Choose a fresh output directory
and a scratch parent on the target mount. A missing disk parent fails before
the first engine starts. Each tier gets its own process.

```bash
mkdir -p ./kv-scratch
CUDA_VISIBLE_DEVICES=0 python "$D/calibrate.py" run --profile "$P" \
  --workload "$D/profiles/traffic.json" --tiers host disk \
  --root ./kv-scratch --out study
cat study/host.jsonl.txt study/disk.jsonl.txt
python "$D/calibrate.py" report study/disk.jsonl --json > disk-report.json
diff -u study/disk.jsonl.json disk-report.json
```

Archive `resolved.json`, `plan.json` and the captures together. Rerun the
saved profile with a fresh output path. Use a new seed for fresh prompts.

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
Change the seed for an independent repeat. The individual scan scripts
reject legacy flags when using a profile. Use `calibrate.py` for overrides.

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

## Reweight a completed scan on CPU

A single static credit affects every request. To test a different traffic mix
without renting a GPU, select exact cells already measured in the **same**
capture. This example changes only the assumed request shares for the study
above. The original profile and phase schedule are verified before analysis.

```bash
python - "$D/profiles/traffic.json" <<'PYTHON'
import json
import sys
rows = json.load(open(sys.argv[1]))["scenarios"]
rows[0]["weight"], rows[1]["weight"] = 0.3, 0.7
with open("mix.json", "x") as dest:
    json.dump({"scenarios": rows}, dest)
PYTHON
python "$D/calibrate.py" report study/disk.jsonl --mix mix.json
```

Read `traffic` for coverage, strict choice changes, faster and slower shares,
worst observed loss on a strict change and mean gain in milliseconds against
the **configured** credit. Positive gain means lower estimated TTFT. Each
alternative uses a **single** credit across all selected cells. Zero and
one are controls. Score ties use half shares for expected regret and never
count as strict changes. Shares weight the mean burst outcomes with the
declared request fractions. An unmeasured cell is an error. An invalid cell
suppresses the aggregate instead of shifting its weight to other scenarios.

These are descriptive estimates from ordinary synthetic holdouts used for
screening. They omit queueing and reuse the observed samples. The mix keeps
the current setting even if a candidate looks promising. Check the per-cell
uncertainty, disagreements and downside before investing in independent replay.

## Validate with AgentBench

Start with a **dry run** on CPU. The [short synthetic trace](profiles/short-trace.jsonl)
has four two-turn sessions. It exercises the replay setup. The bundled long
TraceLab fixture exceeds these example context limits.

```bash
python "$D/calibrate.py" replay study/disk.jsonl --root ./kv-scratch \
  --trace "$D/profiles/short-trace.jsonl" --sessions 4 --requests 8 \
  --clients 1 2 4 --ttft-slo-ms 500 --out replay-plan
```

Check the generated cases. They pin the trace digest and reuse model revision,
engine limits and one GPU per worker. Each arm varies one tier. The current
setting is the rollback value. Zero and full are controls. Distinct qualified
candidates get additional arms. A candidate equal to a control reuses it.
A partial scan supplies only its valid per-cell candidates. A smoke or
functional-only run supplies none.

For an actual run use a separate Linux test host with the Router test
environment, `vllm-router`, vLLM 0.35.0 with `vllm-rs`, AgentInfer 0.2.0,
pytest and at least two idle GPUs. Follow the [suite setup](README.md#run).
Unset model overrides. Use a local TraceLab JSONL with the true session and
request counts. The same trace must fit the measured model limits. Check
that block sizes and the measured filesystem match those on the test host.

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m tests.python.e2e.perf.router_policy.calibrate \
  replay study/disk.jsonl --root ./kv-scratch --workers 2 --execute \
  --trace "$D/profiles/short-trace.jsonl" --sessions 4 --requests 8 \
  --clients 1 2 4 --ttft-slo-ms 500 --out isolated-replay
```

The runner starts fresh workers and a Router per arm and client count.
Disk workers get independent temporary directories and publish filesystem
events. `comparison.json` summarizes successful cells, including TTFT,
throughput and optional goodput (requests meeting the client TTFT limit
per second of replay). Its status is `REVIEW_REQUIRED`. Check the following
before considering a manual change.

1. Confirm target-tier events are applied, [including Disk](README.md#check-router-visibility-separately).
   Verify actual restores and changed dispatch for matching requests. A
   short trace can stay entirely on GPU. Aggregate cache hits and worker
   request counts cannot prove a tier influenced routing.
2. Declare the primary SLO and allowed regressions in advance. Repeat with
   independent, representative traces and varying arm order. Inspect client
   TTFT tails, queueing, throughput, cache reuse and per-scenario regressions.
   A fixed order or a single run can reflect warmup and background activity.
3. Keep the current flag when benefits are uncertain or limits fail.
   To test a qualifying alternative, change only its `--kv-penalty-host`
   or `--kv-penalty-disk` value on an isolated Router. Restore the recorded
   current value to roll back. The tool never changes a serving Router.

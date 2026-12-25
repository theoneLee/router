# Calibrate a KV tier credit

Use this procedure to decide whether a different credit deserves multi-worker
replay. Run it on an **idle, isolated worker** with the same accelerator,
CPU, memory placement and software as the deployment. The probe creates an
in-process engine and isolates its caches between paths. It has no serving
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

The Host and Disk profiles use native offloading. All three tiers require
single rank, dense full attention,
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

## Verify evidence before testing a flag

A full profile run writes one directory per tier under the output path.
Keep the original JSONL and the resolved deployment. Use the following
command on a CPU to rebuild a portable bundle from a complete capture.

```bash
python3 "$D/calibrate.py" report study/host.jsonl --out host-review
cat host-review/report.md
```

- `samples.jsonl` preserves the header and every timed burst, including failures.
  The SHA-256 digest in `report.json` identifies the input.
- `samples.csv` has one row per timed request. Transfer bytes and timings
  prefixed with `burst_` repeat on all requests in the burst. Count them
  once per (seed, path). Missing storage accounting stays empty.
- `report.json` includes the curve, mean and p95 TTFT, requests per second,
  transfer measurements and decision samples. `report.md` is the review
  summary. `deployment.json` and the repeat command describe the resolved
  settings. Use the matching code revision and an empty output path.
- The worker endpoint is the isolated in-process engine. The metrics
  endpoints are its metrics API and its process-local Prometheus registry.
  These bindings are fixed and recorded. Do not supply a production URL.
  A Mooncake profile supplies separate cache service endpoints.

For each input length and burst size, compare **identical prompt IDs** in
random order, using distinct cache namespaces. Cold means an uncached
prefill on an initialized engine. All paths generate exactly one token.
Any first-token mismatch invalidates the entire cell. A missing or reused
prompt digest rejects a v2 capture.

The raw credit estimate is
`(mean_cold_ms - mean_tier_ms) / (mean_cold_ms - mean_gpu_ms)`.
It can be negative or exceed one. Use the unclipped value for analysis.
The decision check clips to [0, 1]. Interpret p25, p50 and p75 only on the
observed winning tail at a fixed input length and concurrency. These are
empirical quantiles across tested prefixes, weighted by request share when
available. They are separate from the paired bootstrap intervals on a
single point. A measured loss followed by at least two sustained wins can
bracket a crossover. An all-win ladder has no measured lower bound. A
missing ratio inside the winning tail suppresses its quantiles. If *every*
tested point is confidently slower, with at least two points and stable
GPU references, try zero as a replay control. An inconclusive point
cannot justify that inference. Keep the current value on serving workers.

Version 2 uses independent prompt seeds for three sets.

1. Fit on matched prefixes at each grid point.
2. For ordinary alternatives, split all valid GPU block counts at this
   input length into equal-mass strata. Take one midpoint per stratum,
   with as many strata as repetitions. The grid is independent of the fit.
3. For disagreement tests, repeat the stratification strictly between the
   rounded scores. Do not use ties. If the interval contains one aligned
   GPU prefix, repeat it with fresh prompts. An empty interval yields no
   split. A change rate close to 100% is expected by construction here.
   It does not predict the share of production decisions that will change.

For each set, `changed_decision_rate` counts strict flips divided by all
bursts. Ties get half a vote when calculating excess TTFT, the chosen
path's mean latency minus the faster alternative's mean latency per burst.
The report compares current and candidate excess separately. A replay
candidate must pass both sets. V1 files retain their original quartile
rivals and single midpoint, labeled `legacy_quartiles_and_midpoint` in
the bundle. Reprocessing cannot create new holdout observations. A new
GPU run from an old profile uses the v2 schedule. To reproduce a historical
report exactly, use its original JSONL with the offline reader.

### Check the disk mount before reserving a GPU

In the pinned vLLM environment on the target Linux host, use a scratch
directory on the intended filesystem.

```bash
mkdir -p kv-scratch
python "$D/calibrate.py" storage-check --root kv-scratch
```

The probe uses vLLM's filesystem I/O implementation and a new 4 MiB
payload. Inspect post-eviction, buffered-hot and, when supported,
direct-read counters. On ext4 a typical result in bytes is 4194304 / 0 /
4194304. Some memory filesystems accept direct I/O with zero storage
reads. The probe alone is always functional evidence. A full run must
also validate actual readers, promotion and GPU transfer on every trial.

## External calibration with Mooncake Store

Use **an isolated, disposable test cluster**. This path uses the native
vLLM 0.35.0 `MooncakeStoreConnector` with a zero-capacity TCP client and
a single memory owner. The [example](profiles/external.json) is loopback
for functional testing. Install `mooncake-transfer-engine-non-cuda==0.3.14`
on CPU-only hosts, or `mooncake-transfer-engine==0.3.14` alongside the
pinned vLLM package on the GPU host. Use only one Mooncake build per
environment. Run commands from the checkout root in separate shells.

Test the native import before starting an engine. On the CUDA 13 T4
image, this Mooncake wheel needed the CUDA 12 runtime as well. If the
import reports missing `libcudart.so.12`, install the runtime in a private
directory and scope the library path to your test shells.

```bash
python -c 'from mooncake.store import MooncakeDistributedStore'
# Only for the missing CUDA 12 runtime error
python -m pip install --target ./mc-runtime --no-deps nvidia-cuda-runtime-cu12==12.9.79
export LD_LIBRARY_PATH="$PWD/mc-runtime/nvidia/cuda_runtime/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python -c 'from mooncake.store import MooncakeDistributedStore'
```

First start a test master on the cache host with its own ports. Keep it
on a private test network. Use a fresh run ID and update cache IP, worker
IP, RPC and metadata ports consistently in the profile on both machines.

```bash
CACHE_IP=127.0.0.1
mooncake_master --rpc_address="$CACHE_IP" --rpc_port=50051 \
  --metrics_host=127.0.0.1 --metrics_port=9003 --enable_http_metadata_server=true \
  --http_metadata_server_host="$CACHE_IP" --http_metadata_server_port=18080
```

In a second shell on that host, start the memory owner. It publishes an
owner marker and removes it on normal exit. Choose a lifetime covering
model startup and the entire run. The owner must stay alive.

```bash
D=tests/python/e2e/perf/router_policy
python "$D/external_store.py" serve --profile "$D/profiles/external.json" --seconds 1800
```

On the inference host, verify independent client visibility, the owner
endpoint, a byte-for-byte read, a registered multi-buffer read and removal
of a unique 1 MiB key. This command needs no GPU.

```bash
D=tests/python/e2e/perf/router_policy
P="$D/profiles/external.json"
python "$D/external_store.py" probe --profile "$P"
python "$D/calibrate.py" check --profile "$P" --tiers external
```

A protocol probe never estimates a credit. On an isolated GPU host use
the following command to attempt actual inference. Start with
`--smoke-only` and a separate output path if needed.

```bash
CUDA_VISIBLE_DEVICES=0 python "$D/calibrate.py" run --profile "$P" --tiers external --out remote-study
```

Only the local engine prefix cache is reset. Each path uses a fresh
namespace. Never invoke a connector-wide reset on a shared cache.
Stop the dedicated owner and master after the run to discard test KV.

The reader requires actual matched Store keys, a single memory replica
on the declared owner, exact byte counts returned into the registered
buffers, output agreement and receiver queue observations. It checks
distinct non-loopback addresses and different Linux boot identifiers.
Same-host runs stop after functional verification. The connector's
`network_seconds` includes the synchronous Store call through GPU delivery.
It overlaps the reported load time. Do not add the two or treat the call
as pure wire latency. Queue time measures the local receive queue only.

Cross-node GPU results still need independent validation. The existing
AgentBench launcher covers Host and Disk. External deployments must also
demonstrate that Router sees the intended shared tier and changes
dispatch before any manual rollout.

## Read the result

The JSONL header holds the requested `deployment`, measured `effective`
settings and GPU blocks. Native profiles also record CPU chunks and
bytes per chunk. Compare them with your
worker before interpreting timings. Keep the raw file, its `.json` summary,
`.txt` report and driver and hardware details together. The offline reader
rechecks the schedule and counters using only the Python standard library.

### Worked example

Use the [second deployment](profiles/deployment.json) with the explicit
4 GiB CPU KV override in `standard.json` from the quick start. Run from
the repository root on an isolated GPU.

```bash
D=tests/python/e2e/perf/router_policy
CUDA_VISIBLE_DEVICES=0 python "$D/calibrate.py" run --profile standard.json \
  --input-lengths 1536 --prefix-tokens 512 768 1024 --concurrency 1 2 \
  --repeats 6 --seed 4933000 --tiers host --out host-study
cat host-study/host/report.md
```

On one T4 with Qwen2.5-0.5B, 1,024 cached tokens at concurrency one
gave mean TTFTs of 221.34 ms cold, 116.75 ms on GPU and 122.18 ms on
Host. The fitted ratio was 0.9481. The configured value was 0.6.
The two independent checks explain the `KEEP_CURRENT` result.

| GPU alternatives | Strict changes | Current excess TTFT | Candidate excess TTFT | Gain, paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Fixed grid | 2/6 | 11.76 ms | 0.00 ms | [0.00, 28.09] ms |
| Strict disagreement | 6/6 | 36.53 ms | 0.00 ms | [22.62, 49.22] ms |

The fixed-grid interval includes zero. Six bursts are useful for a
first pass. With few changed choices, increase `--repeats` and use
a new seed before drawing conclusions. At concurrency two the raw
ratios exceeded one. The measurement includes scheduling and batching.
Inspect the three paths separately before interpreting an out-of-range
ratio. It does not measure relative memory bandwidth.

A 24-round follow-up using only the same 1,024-token prefix at
concurrency one (`--seed 7140000`) illustrates the control check.
The new estimate was 0.9667 and changed 5/24 ordinary choices. Mean
excess fell from 7.35 ms to 0.24 ms, with a paired gain interval of
[1.61, 13.60] ms. However, zero credit gave 43.11 ms excess and full
credit gave 0.00 ms. The candidate lost to one of these controls, so
it stayed at `KEEP_CURRENT`. The full-credit control is a diagnostic.
It does not establish a deployable optimum.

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

With `report --mix ... --out ...`, the bundle also includes `mix.json`
and the command for applying the same mix after a rerun.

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

# Self-contained GPU experiments

All executable project code for this runner lives in `osp_gpu`. Copying this
folder to another checkout is sufficient; it imports neither of the earlier
simulation/training packages. Third-party dependencies remain PyTorch, NumPy,
PyArrow for optional Parquet preparation, and SentencePiece for tokenized corpora.
[TensorBoard logging](#tensorboard) is optional and off by default. Linux is the CUDA execution target.

This is new source, not the source frozen for historical Stage A or B/C. See
[PRELIMINARY.md](PRELIMINARY.md) for the separately authorized two-GPU C4 check
and [its measured results](reports/preliminary_c4/README.md). Historical
research records, caps, checkpoints, and ledgers are unchanged. Reproduce those
runs from their frozen revisions. The earlier `pilot`, `contract`, and `report`
modules are retired; the old external direct-pilot launcher and root-level pilot
tests belong to those historical revisions too. The new entry point is
`python -m osp_gpu`, with a new output directory and its own bounded ledger.

See [CONFIGURATION.md](CONFIGURATION.md) for the complete architecture, dataset,
worker-assignment, and batching guide, [SCALING_PLAN.md](SCALING_PLAN.md) for the
research gates from short checks to full C4, and `configs/` for R/WikiText, R/C4, and
C8/local-data examples. Language models now default to **RoPE, RMSNorm and
SwiGLU** with bias-free projections and residual initialization scaled by global
depth. [Model configuration](CONFIGURATION.md#model-architecture) covers the
independent switches and the previous architecture. Historical
checkpoints require their original source. Checkpoint and ledger records use format 4.

## Four-GPU adversarial study

Read the [training-only research plan](RESEARCH_PLAN.md) and use [the staged C4 runbook](STRESS.md) for the 150M and 400M DiLoCo,
SDP and combined experiment. Start with `make stress-preview` and
`make stress-plan` for offline setup. It has its own cache, budget and ledgers.

## Makefile quick start

See [DDP performance](DDP_PERFORMANCE.md) for two-worker C4 presets.
`make ddp` and `make ddp-fast` detect a pair of RTX 5090s and tune the
60M and 150M recipes. The original 60M preset remains available on other
hosts. Use `make ddp-matched` for the original matched comparison.
`make ddp-bench` runs one eight-step trial of the selected settings.

For **DiLoCo, SDP and combined** on two RTX 5090s, see the
[C4 performance measurements and commands](reports/methods_5090/README.md).
Use `make diloco-fast`, `make sdp-fast` or `make c50-fast` with a prepared
study. These opt-in targets preserve the plan's update count, effective batch,
block assignment and synchronization interval. Their output directories
are separate from the matched commands below.

On the GPU server, run the [Makefile](../Makefile) from the repository root.
It uses the existing screening plans and prepared C4 cache. For a new host,
follow [C4 preparation](FULL_C4.md) first.

```sh
cd /workspace/diloco_research
make help
make -n ddp
```

The last command previews the launch. Choose **one** training command below
when both GPUs are available. Each starts a fresh timestamped run with
TensorBoard logging enabled. The runner starts both workers.

| Command | Method | Plan | Synchronization |
|---|---|---|---|
| `make ddp` | Tuned DDP | `r.json` with hardware-specific settings | Full gradients every update |
| `make ddp-matched` | Matched DDP | `r.json` | Full gradients every update |
| `make diloco` | Pure DiLoCo | `d50.json` | Full-model changes every 50 updates |
| `make sdp` | SDP | `o.json` | Shared gradients every update |
| `make c50` | DiLoCo + SDP | `c50.json` | Shared changes every 50 updates |

The default study is `screening-60m-seed7`. The four matched commands use the same
study directory. Tuned DDP has a separate directory. The plan controls
the effective batch size, step count and time cap.
The standard screening plans use microbatches of 8 and 400 optimizer updates.
Use `make -n diloco STUDY=full-c4-60m-seed7` to preview a different plan.

| Purpose | Default path |
|---|---|
| Python | `/workspace/osp-env/bin/python` if present, otherwise `python3` |
| Plans | `/workspace/osp-plans/screening-60m-seed7/` |
| Runs | `/workspace/osp-runs/screening-60m-seed7/<method>-<timestamp>/` |
| Events | `/workspace/osp-tensorboard/screening-60m-seed7/<method>-<timestamp>/` |

Override `PYTHON`, `WORKSPACE` or `STUDY` on the make command line.
The dashboard runs separately. If you already have port 6005 forwarded,
open [TensorBoard](http://localhost:6005) and select the new run.
See [Reading the dashboard](#reading-the-dashboard) for comparable curves.

### Clear logs for one study

| Command | Action |
|---|---|
| `make clean-preview` | List eligible files without moving anything |
| `make clean` | Archive both TensorBoard events and session logs |
| `make clean-tensorboard` | Archive only TensorBoard event files |
| `make clean-logs` | Archive only `session-*.log` files |

Cleanup uses the same `STUDY` selector as training. It moves files under
`/workspace/osp-log-archive/<timestamp>-<id>/`, preserving their relative
paths. This clears the working directories without freeing disk space.
To restore a file, move it back to its original relative path under
`/workspace`. Restart the dashboard if it still shows cached curves.

Only completed, failed and paused runs with no sessions left are eligible.
Locked, active and resumable runs are skipped. TensorBoard events must match
the run's output path and binding. Independent comparison exports are left
alone. Plans, data, checkpoints, ledgers, reports and `rounds.jsonl` stay in
place so you can [replay comparisons](#compare-existing-runs-without-retraining).

### Archive all experiments and clear TensorBoard

Use `make clean-all-preview` to list the folders that would move. Run
`make clean-all` to archive **every study**, regardless of `STUDY`. This
includes paused runs, checkpoints, ledgers, reports, logs and standalone
TensorBoard comparisons. Finish any active jobs first and avoid starting
new ones during cleanup. A locked or unsettled run blocks the entire move.

The command moves the contents of `/workspace/osp-runs/` and
`/workspace/osp-tensorboard/` into matching subdirectories under
`/workspace/osp-log-archive/all-<timestamp>-<id>/`. It leaves both output
roots empty and preserves plans, datasets and earlier archives. The move
requires the archive and outputs to share a filesystem and does not reclaim
disk space. Restart TensorBoard if old curves remain cached.

To resume a paused run, first restore its archived run and event directories
to their original paths. Keep any newer outputs separate.

## Choosing a two-GPU C4 configuration

For a matched comparison, use the four files below or generate the same four
arms for [all English C4 training shards](FULL_C4.md). The checked-in screening
files use 400 updates and a bounded text selection. All four share the same
full model, tokenizer, data order, seed, inner optimizer, and evaluation grid.

| Method | Screening configuration | What the two GPUs share |
|---|---|---|
| Baseline DDP | [r.json](configs/screening_c4/r.json) | Full-model gradients every update through PyTorch DDP |
| DiLoCo only | [d50.json](configs/screening_c4/d50.json) | Full-model parameter changes every 50 updates |
| SDP only | [o.json](configs/screening_c4/o.json) | Gradients for shared parameters every update |
| DiLoCo + SDP | [c50.json](configs/screening_c4/c50.json) | Changes to shared parameters every 50 updates |

The letter O denotes overlapping subnetworks. O and C50 have identical block
assignments. The separate [r_c4.json](configs/r_c4.json) example uses a single
GPU and a byte vocabulary. The [preliminary configurations](PRELIMINARY.md)
are short execution checks with different step counts across methods.

## Read the code in this order

| File | Responsibility |
|---|---|
| `config.py` | Parse R/O/D/C/A and resolve a validated run plan |
| `models.py` | Dictionary-configured model, residual/Transformer blocks, name-seeded initialization |
| `ownership.py` | Configurable fixed worker/block assignments, tensor shapes and counts |
| `corpus.py`, `data.py` | Configurable corpus preparation, memory-mapped bytes/token IDs, context-aware worker batches |
| `sharded_corpus.py`, `token_stream.py` | Resumable packed shards and bounded mappings across shard boundaries |
| `data_verification.py`, `comparison.py` | Once-per-launch corpus verification and matched comparison configuration generation |
| `optim.py`, `state.py` | Native AdamW, schedule, owned reference/momentum state and validation |
| `algorithms.py` | The two numerical paths: gradient synchronization or local updates |
| `messages.py`, `transport.py` | Measured socket frames and optional NCCL holder reductions |
| `worker.py`, `runtime.py` | Worker commands and the complete-round release barrier |
| `inference.py` | Per-request key/value cache for next-token inference |
| `evaluation.py`, `checkpoint.py` | Full-model GPU evaluation and complete-state restart |
| `final_evaluation.py` | Explicit checkpoint selection and one bounded holdout evaluation |
| `metrics.py` | Communication, data and structural compute accounting |
| `tensorboard_logging.py` | Optional coordinator writer for per-worker and global metrics |
| `run.py`, `guard.py` | Bounded execution, clean pause/resume, durable reports and ledger |
| `device.py`, `utils.py` | Precision/device setup and canonical source/artifact identity |

The coordinator handles metadata only. Numerical reductions run among parameter
holders. Subnetwork training and optimizer state stay on the assigned workers.
The matched evaluator assembles the full union in a separate process. Fast
monitoring assembles a single temporary read-only full model on rank 0 for partial arms.

## Experiment rules

| Arm | Ownership | Synchronization | Optimizer order |
|---|---|---|---|
| `R` | Full | Gradients every step | Average, unique global clip, AdamW |
| `O` | Fixed overlap | Holder gradients every step | Holder average, unique global clip, AdamW |
| `D<num>` | Full | Deltas every num steps | Local clip/AdamW, outer Nesterov |
| `C<num>` | Fixed overlap | Holder deltas every num steps | Local clip/AdamW, outer Nesterov |
| `A<num>` | Fixed overlap | Holder deltas every num steps | Local clip/AdamW, endpoint averaging |

`num` is any positive integer, without leading zeros. R/D require coverage one;
O/C/A default to 0.5. Coverage selects `ceil(coverage * workers)` holders per
non-shared block; the first/last block are shared by default. Explicit cyclic
or per-block assignments are also supported. Input/output components remain
shared. Coverage is not a fraction of total parameters. C1 remains different
from O. Worker count is configurable and defaults to four.

For D/C, delta is `reference - local`, never divided by the interval. The default
outer update is `b_next = .9*b + mean_delta` and
`x_next = reference - .7*(mean_delta + .9*b_next)`. A installs
`reference - mean_delta`, retaining the subtraction order of the reference
algorithm. Local Adam states are never averaged or reset at a boundary. R/O
count every unique gradient once when computing their shared clipping norm.
`training.optimizer`, `training.lr_schedule`, `training.grad_clip_norm`, and
`training.outer_optimizer` expose the numerical settings in every example JSON.
See CONFIGURATION.md for their fields, validation, and schedule semantics.

The tiny LM retains width 128/four heads; small retains width 512/eight heads.
Both default to six pre-norm blocks, rotary positions, RMSNorm, packed SwiGLU,
no dropout and tied embedding/output weights. Residual classifier defaults
remain unchanged. Depth, residual width, heads, MLP expansion, context, and
residual input/output dimensions are configurable. `head_dim` can make attention
width independent of residual width. Text uses bytes by default, or a pinned
SentencePiece tokenizer; context comes from the model. Invalid shapes or assignments
fail before launch. FP32/math attention remains the default; BF16 computation and
FlashAttention are explicit options with FP32 optimizer state. The LR floor is held after its budget.

## Next-token inference

Use [CachedDecoder](inference.py) on an assembled language model with fixed
weights. For an RTX 5090, use a dedicated BF16 inference copy on CUDA with
the Blackwell environment. Keep the training model and optimizer state in FP32.

```python
import torch
from osp_gpu.inference import CachedDecoder

# model is a separate, loaded full model. prompt_ids is [batch, time] on CUDA.
model.eval().to(device="cuda", dtype=torch.bfloat16)
model.tie_weights()
decode = CachedDecoder(model)
logits = decode(prompt_ids)                  # [batch, vocab]
next_ids = logits.argmax(dim=-1, keepdim=True)
logits = decode(next_ids)                    # process just the new token
decode.reset()                               # release the cache before a new prompt
```

The first call accepts a nonempty batch of equal-length, unpadded prompts.
Subsequent calls take one token per sequence up to the configured context limit.
The decoder stores keys and values at their attention dtype, allocates once per
block and projects only the final token to the vocabulary. Call `reset()` after
changing model weights, batch, precision or device. Full-model loss evaluation
continues to score every target. Timing and memory measurements in historical
reports predate these architecture changes.

## Configuration and launch

`example.json` is an illustrative bounded C32 configuration, not a newly approved
research allocation. Edit a copy. For R/D remove `coverage` or set it to 1. For
other intervals make step, evaluation and checkpoint limits multiples of that
interval. Keep hardware, data, precision and accounting comparable across arms.

On the intended Linux x86-64/Python 3.12 GPU host, `requirements.cuda.lock`
pins CUDA 12.6/PyTorch 2.9.1. For RTX 50-series GPUs use
`requirements.blackwell.lock` with CUDA 12.8 as shown in PRELIMINARY.md.
Both locks include TensorBoard. Use the original revision's lock to reproduce
an archived environment. Installing
packages or preparing data is separate from executing models.

```sh
python -m pip install -r osp_gpu/requirements.cuda.lock
python -m osp_gpu prepare-data --config osp_gpu/example.json
python -m osp_gpu validate --config osp_gpu/example.json
python -m osp_gpu run --config osp_gpu/example.json --output ./runs/c32-seed7
```

`validate` builds metadata only, with no model construction or CUDA initialization.
`prepare-data` uses the configured dataset recipe: the pinned WikiText recipe,
local text/JSONL/Parquet files, or public Hugging Face shards such as AllenAI C4.
Text and JSONL (including gzip) stream to an immutable byte or token-ID cache; limits bound
the selected corpus. No official test split is selected automatically. The same
cache can be reused with different model contexts. Paths in the JSON are resolved
relative to the launch working directory.

Use `transport="nccl"` for one exclusive CUDA device per worker. R can select
`execution.gradient_backend="ddp"` for native PyTorch DDP. It requires concurrent
workers; D/C/A continue to use holder reductions. `training.microbatch_size`
controls activation memory without changing the effective `training.batch_size`.
All C4 comparison arms use 8 sequences per training microbatch and 64 accumulation
passes per worker update. The evaluation batch size is independent. Check the
actual plan with `python -m osp_gpu validate --config PATH` because previously
generated JSON files keep their explicit settings. Groups and
collectives follow global component order. Each NCCL chunk uses a stream wait
before its consumer or the next process group. Use `transport="socket"` for the CPU-staged reference transport;
it can run multiple sequential logical workers on one GPU (`concurrent=false`)
or a single worker. Provide one device entry per configured worker.
CPU device settings remain available for opted-in correctness fixtures, using
the same implementation. Do not assign multiple NCCL ranks to one GPU.

Matched evaluation uses a separate process on `evaluation_device`, defaulting to worker
0's device. Workers pause at the released boundary. Evaluation does not join
NCCL groups; snapshots use measured socket frames. Budget VRAM for the temporary
full model in addition to any resident worker state and process contexts. Peaks
are reported per process; their sum is not a measured joint physical peak.

For full-coverage arms the fast targets split the monitor prefix across released
replicas. For partial SDP and combined arms, rank 0 obtains exactly its missing
FP32 tensors from their holders over NCCL, scores the entire prefix and discards
its temporary model. The other ranks keep their own training subnetworks.
The report separates `nccl_training_operand_bytes` from `nccl_monitor_operand_bytes`.
The latter counts send and receive submissions. Both are included in the raw
`nccl_collective_operand_bytes` diagnostic.
The separate evaluator still handles other splits. The training path uses
compiled features and fused cross-entropy for each worker's own model.

### CPU and GPU synchronization

All arms transfer the effective input and target batch once per local update,
then slice microbatches on the device. This keeps the full batch of inputs and
targets resident during the update. For C4 at 512 × 1,024 with two int64 tensors,
this takes about 8 MiB per worker. Activations still use the microbatch size.

Workers accumulate detached weighted losses in order in FP64. The CPU checks
the total after the last backward pass, before applying an optimizer update
or reporting local completion. A nonfinite loss can therefore reach backward
before the update fails. D/C/A read the gradient norm and clipping decision
with the loss. Parameter and optimizer checks batch their flags by device.
Evaluation reads its loss sum once per split. DDP still averages gradients
during the last backward pass.

Workers report their completed step after reduction. The coordinator waits
for all workers at the expected step, releases the round and waits for every
acknowledgment before advancing. Initialization checks ownership and shapes.
Training, monitoring and ordinary inspection do not hash model tensors.
The barrier checks progress and order but cannot detect a silent numerical
disagreement between holders. Snapshot transfers still use socket checksums.
Checkpoints, explicit state diagnostics and final holdout integrity checks
retain full-state fingerprints. Compare timings using the same source revision.

Ctrl-C requests a clean pause at the next complete round. Resume explicitly:

```sh
python -m osp_gpu run --config osp_gpu/example.json --output ./runs/c32-seed7 --resume
```

Resume requires an unchanged configuration/source/data identity, a verified clean
pause report, and its complete checkpoint. It consumes the remaining seconds and
session slots. Failures have no fresh retry. `reconcile --output ...` charges an
unclean lost supervisor's entire remaining reservation and marks it failed.
Supervision stops the job process group; it does not stop provider billing.

## Timestamped run directories

For repeated experiments, pass `--experiment-dir` with a group name that
identifies the study, model and seed. The launcher adds the method and current
UTC time. Use the same `.../osp-runs/<study>` for DDP and DiLoCo. If you append
a matching arm such as `/r` or `/d50`, the launcher drops that extra component
for fresh timestamped runs. Both methods appear directly under
`.../osp-tensorboard/<study>/` when logging is enabled.
After data verification, it prints the resulting path before training
and includes it in the final JSON as `output`. Each invocation starts a **fresh
run with its own ledger**. TensorBoard is optional.

```sh
python -m osp_gpu run \
  --config /workspace/osp-plans/screening-60m-seed7/r.json \
  --experiment-dir /workspace/osp-runs/screening-60m-seed7 \
  --tensorboard
```

For example, a DDP launch at 05:39:14 UTC on December 13, 2026 creates
these directories when logging is enabled.

```text
/workspace/osp-runs/screening-60m-seed7/DDP-20261213-053914Z/
/workspace/osp-tensorboard/screening-60m-seed7/DDP-20261213-053914Z/
```

DiLoCo with H=50 uses the prefix `DiLoCo-H50`. If runs of the same method
start in the same second, subsequent directories get `-2`, `-3`, and so on.
Use `--output PATH` for an exact destination. For a clean pause with sessions
remaining, use `--resume --output PATH` with the full timestamped path and
unchanged config. Add `--tensorboard` to continue logging. Existing directories
are never renamed.

## TensorBoard

Add `--tensorboard` to `python -m osp_gpu run` to mirror metrics to local event
files. Existing reports, session logs, JSONL files and checkpoints remain in
the run directory. Only the coordinator writes events. Workers perform no extra
collectives or inspections for logging. The writer runs inside the supervised
job, so its overhead counts toward the time and memory limits.

For an existing RTX 50-series server environment, install the updated lock
from the repository root. This also installs the TensorBoard dashboard.

```sh
uv pip install --python /workspace/osp-env/bin/python -r osp_gpu/requirements.blackwell.lock
uv pip check --python /workspace/osp-env/bin/python
source /workspace/osp-env/bin/activate
tensorboard --version
```

This example assumes a prepared corpus, an approved plan and a fresh run output.

```sh
plan=/workspace/osp-plans/screening-60m-seed7
runs=/workspace/osp-runs/screening-60m-seed7
python -m osp_gpu run --config "$plan/r.json" --output "$runs/r" --tensorboard
```

For a separate DiLoCo run use `"$plan/d50.json"` and `"$runs/d50"`. Start
the dashboard in another shell on the server. One dashboard can watch all arms.

```sh
tensorboard --logdir /workspace/osp-tensorboard --host 127.0.0.1 --port 6006
```

On your Mac, keep `ssh -N -L 6006:127.0.0.1:6006 vastai` open and visit
[localhost:6006](http://localhost:6006). The dashboard stays on the server's
loopback interface.

### Experiment directories and resumes

Use one output parent per experiment, including model, seed and any other
settings that distinguish comparisons. With `.../osp-runs/<experiment>/<arm>`,
the default event root is the sibling `.../osp-tensorboard`. Elsewhere the
default is `./osp-tensorboard` in the launch directory. Set
`--tensorboard --tensorboard-dir /path/to/events` to override the root.

```text
/workspace/osp-tensorboard/
  screening-60m-seed7/
    DDP/
    DiLoCo-H50/
    SDP/
    DiLoCo-SDP-H50/
  screening-150m-seed7/
    DDP/
```

The output's parent directory supplies the experiment name. For exact
`--output` paths the resolved method and synchronization interval supply the
event directory name. With [timestamped runs](#timestamped-run-directories),
the event directory uses the generated run name. Manual full-gradient
runs use `R-manual`, and endpoint averaging uses `Average-SDP-H<num>`.
Fresh runs claim distinct directories even if launched concurrently. A name
collision adds a short binding hash and counter. Each event directory has a
`run.json` pointer to its original output and binding. The launcher prints
the path and records it in that session's `ledger.json` entry.

Use `--resume --tensorboard` to append at the next global step in the same
directory, including when the original root was custom. Keep the event directory
and its pointer intact. Omitting the flag disables logging for that session.
Enabling it later does not backfill earlier steps. A missing TensorBoard package
fails before reservation. Writer errors during training disable the mirror and
appear in `session-<n>.log`. The original run records remain authoritative.
This source change affects checkpoint identity. Resume older runs from their
frozen revision.

### Reading the dashboard

Select runs from one study and set **Step** as the horizontal axis, with
**smoothing 0**. One step is one optimizer update per worker. The screening
recipe uses 1,048,576 training targets per step across two workers. A round is
one synchronization, which spans one step for DDP and SDP and 50 for D50 and
C50. The logger consumes existing summaries after release. It adds no worker
messages, barriers or evaluations. Expect D50 charts to advance in bursts.

| Chart | How to read it |
|---|---|
| `FullModel/monitor_loss` | Primary quality comparison. Lower is better. Same fixed monitor prefix at step 0 and each evaluation, including the endpoint. For SDP and C50 the evaluator assembles **all** blocks. |
| `FullModel/monitor_perplexity` | Exponential of the same language model loss. Compare only with the same tokenization. |
| `Training/full_replica_loss_mean_50_steps` | DDP and DiLoCo local pre-update losses over steps 1–50, 51–100, and so on. DiLoCo workers may have different weights within each interval. |
| `Training/subnetwork_loss_mean_50_steps` | SDP and C50 local predictions through each worker's assigned blocks. These losses cannot measure the assembled model's quality. |
| `Workers` and `Training/*worker_loss_range*` | Per-worker window means and their max minus min. Workers see different batches. This spread does not measure parameter drift. |
| `Budget` | Cumulative training targets, estimated training TFLOPs, sync rounds, modeled training transfer and training NCCL operands. |
| `Performance` | Window throughput uses total targets divided by total round time, excluding evaluation and saving. Child elapsed time includes both through the observation. |
| `Round_H1`, `Round_H50`, etc. | Raw round timing, losses and available local gradient norms. Compare only within a common interval and scope. DDP performs reductions during backward, outside the post-local timer. |
| `Run/guide` in Text | Model size, worker block assignments, parameters per worker, seed, batch information and chart definitions. |

Training windows use the configured evaluation interval and include equal
numbers of targets per worker. A partial window at a pause, resume or short
endpoint is omitted. The full-model endpoint remains visible. Use
`Budget/training_targets` to verify equal data exposure. Compare
`Budget/modeled_training_transfer_GiB` with the separate cross-check
`Budget/NCCL_training_operand_GiB`. The raw totals, monitoring operands,
and socket bytes live under `Diagnostics` and do not determine the ranking. See the [four-worker estimates](CONFIGURATION.md#four-worker-compute-and-communication)
for the expected training volume per synchronization and FLOPs per step.
The snapshot subset is already in the socket total. The two measures cannot
be added to infer physical network traffic. A lower operand count at one
step does not establish lower communication to equal quality.

Existing `Loss/monitor` and `Evaluation/perplexity` tags remain available.
The old `Loss/train` mixed single-step and H-step averages. New runs replace
it with the named window and round charts. The detailed Communication,
Compute, Optimizer and Memory groups retain observation counters, per-worker
clipping counts and process peaks. Use JSON for exact integer counts.

### Compare existing runs without retraining

To create a **static** TensorBoard group, pass the original run directories,
one per method. Pick an endpoint evaluated by every run. For example, with
two runs stored under exact output paths:

```sh
runs=/workspace/osp-runs/screening-400
python -m osp_gpu.tensorboard_compare \
  --through-step 200 \
  --output /workspace/osp-tensorboard/compare-screening-through-200 \
  "$runs/r" "$runs/d50"
```

Substitute timestamped run paths if applicable. Append the SDP or C50 run
directory when available. The exporter reads `run.json`, `report.json` and
`rounds.jsonl`, checks shared settings and observations, and requires a new
output directory. The source events and ledgers are untouched. Runtime
differences produce a warning. Use Step for exports as the event wall times
reflect export time. Older records lack some timings, which are omitted.

With native DDP included, `VsDDP/monitor_loss_minus_DDP` is negative when
the selected method has lower full-model loss at that step. The
`VsDDP/NCCL_training_operand_fraction` chart divides cumulative training operand bytes by DDP's
at equal step counts. It omits points with a zero denominator. Neither chart
substitutes for a prospective quality target and a separate holdout test.

## Results and accounting

Each output directory contains `run.json`, `ledger.json`, `report.json`, session
logs, `rounds.jsonl`, and complete `checkpoint-<step>` directories. Reports retain monitor curves,
per-round worker loss/norm summaries and clipping counts, target exposures, estimated FLOPs,
per-process memory, communication observations, and checkpoint identity. Optional
`quality_target` stops at the first two consecutive qualifying observations. The
caller must supply a justified target; the historical tiny-model Q is not silently
reused for other models or evaluation prefixes.

An optional prepared `holdout` can be evaluated separately, once, using the
completed run's selected full-model checkpoint. This never advances training;
see [FINAL_EVALUATION.md](FINAL_EVALUATION.md) for selection, limits, and records.

Socket counters count actual successful framed writes through the last inspection,
including control, evaluation and checkpoint messages. They exclude Python
bootstrap and final shutdown. NCCL counters record collective operand volume,
**not** NCCL wire traffic; physical link bytes remain null. Host staging bytes
are separate. Failed-run counters can be incomplete and are labeled lower bounds.
Clean resumes carry the prior report's counters forward and add new startup and
restore traffic. Neither tensor volume nor a single-host timing result establishes
WAN savings or equal-quality communication savings by itself.

## Validation

For the current verification-only scope and a short two-GPU test command, see
[VERIFY.md](VERIFY.md). It uses tiny fixtures and launches no C4 research run.
The [2026-12-12 verification record](reports/verification_2026_12_12/README.md)
contains the latest server results and their scope.

The source-only suite does not import PyTorch:

```sh
python -m unittest osp_gpu.tests.test_static -v
```

Logging tests use mocked workers. The event-file readback test runs when
TensorBoard is installed.

```sh
python -m unittest osp_gpu.tests.test_tensorboard -v
```

Configuration, data, transport, and mocked-supervisor tests do not construct models. Data
tests use only local fixtures/mocked HTTP and CPU tensors; Parquet is skipped
when PyArrow is unavailable:

```sh
python -m unittest osp_gpu.tests.test_config osp_gpu.tests.test_optim osp_gpu.tests.test_data osp_gpu.tests.test_transport osp_gpu.tests.test_runner -v
```

Model/runtime tests require explicit opt-in. They use synthetic residual data or
generated token tensors and a preserved original model fixture. CUDA tests are
separate; the four-device cases check holder collectives and same-backend restart.
Tests also cover variable depths/contexts, 1/2/3/5-worker layouts, irregular
assignments, and a two-rank NCCL restart. These commands are for a later authorized
validation session:

```sh
OSP_RUN_MODEL_TESTS=1 python -m unittest osp_gpu.tests.test_models osp_gpu.tests.test_runtime -v
OSP_RUN_CUDA_TESTS=1 python -m unittest osp_gpu.tests.test_cuda -v
```

The earlier root `tests_gpu` suite targets the retired pilot API. Use this package's
self-contained suite for new source and frozen revisions for historical tests.

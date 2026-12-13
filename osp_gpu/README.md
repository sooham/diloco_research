# Self-contained GPU experiments

All executable project code for this runner lives in `osp_gpu`. Copying this
folder to another checkout is sufficient; it imports neither of the earlier
simulation/training packages. Third-party dependencies remain PyTorch, NumPy,
PyArrow for optional Parquet preparation, and SentencePiece for tokenized corpora. Linux is the CUDA execution target.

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
C8/local-data examples. Existing defaults remain compatible at the architecture
and algorithm level; new checkpoint and ledger records use format 4.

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
| `evaluation.py`, `checkpoint.py` | Full-model GPU evaluation and complete-state restart |
| `final_evaluation.py` | Explicit checkpoint selection and one bounded holdout evaluation |
| `metrics.py` | Communication, data and structural compute accounting |
| `run.py`, `guard.py` | Bounded execution, clean pause/resume, durable reports and ledger |
| `device.py`, `utils.py` | Precision/device setup and canonical source/artifact identity |

The coordinator handles metadata only. Numerical reductions run among parameter
holders. Only the evaluator builds the full union model for subnetwork arms.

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
Both default to six pre-norm blocks, 4x GELU MLPs, learned positions, no dropout,
tied embedding/output weights and the same parameter names. Residual defaults
also remain unchanged. Depth, residual width, heads, MLP expansion, context, and
residual input/output dimensions are configurable. `head_dim` can make attention
width independent of residual width. Text uses bytes by default, or a pinned
SentencePiece tokenizer; context comes from the model. Invalid shapes or assignments
fail before launch. FP32/math attention remains the default; BF16 computation and
FlashAttention are explicit options with FP32 optimizer state. The LR floor is held after its budget.

## Configuration and launch

`example.json` is an illustrative bounded C32 configuration, not a newly approved
research allocation. Edit a copy. For R/D remove `coverage` or set it to 1. For
other intervals make step, evaluation and checkpoint limits multiples of that
interval. Keep hardware, data, precision and accounting comparable across arms.

On the intended Linux x86-64/Python 3.12 GPU host, `requirements.cuda.lock`
retains the historical exact CUDA 12.6/PyTorch 2.9.1 dependency set. RTX 50-series
requires newer CUDA wheels; use the CUDA 12.8 instructions in PRELIMINARY.md. Installing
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
controls activation memory without changing the effective `training.batch_size`. Groups and
collectives follow global component order, with bounded chunks and no overlap
between groups. Use `transport="socket"` for the CPU-staged reference transport;
it can run multiple sequential logical workers on one GPU (`concurrent=false`)
or a single worker. Provide one device entry per configured worker.
CPU device settings remain available for opted-in correctness fixtures, using
the same implementation. Do not assign multiple NCCL ranks to one GPU.

Evaluation uses a separate process on `evaluation_device`, defaulting to worker
0's device. Workers pause at the released boundary. Evaluation does not join
NCCL groups; snapshots use measured socket frames. Budget VRAM for the temporary
full model in addition to any resident worker state and process contexts. Peaks
are reported per process; their sum is not a measured joint physical peak.

Ctrl-C requests a clean pause at the next complete round. Resume explicitly:

```sh
python -m osp_gpu run --config osp_gpu/example.json --output ./runs/c32-seed7 --resume
```

Resume requires an unchanged configuration/source/data identity, a verified clean
pause report, and its complete checkpoint. It consumes the remaining seconds and
session slots. Failures have no fresh retry. `reconcile --output ...` charges an
unclean lost supervisor's entire remaining reservation and marks it failed.
Supervision stops the job process group; it does not stop provider billing.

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

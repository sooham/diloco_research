# Configuring models, datasets, and workers

A run JSON has `model`, `experiment`, `training`, `execution`, `run`, and,
for a language model, `data_root` plus an optional `dataset`. The default dataset
is the pinned historical WikiText recipe. Unknown keys fail validation. Paths
are resolved relative to the launch working directory. One JSON describes one
run; there is no implicit inheritance or sweep expansion.

For matched runs, use the [C4 configuration generator](FULL_C4.md#balanced-sdp-and-combined-assignments).
It generates one fixed assignment for SDP and combined and writes it to both files.
The checked-in two-GPU example in `configs/screening_c4/` uses these four configurations.

| File | Method | Block assignment | Gradient backend | Outer optimizer |
|---|---|---|---|---|
| `r.json` | R, baseline DDP | Full | `ddp` | None |
| `d50.json` | D50, DiLoCo | Full | `manual` | Nesterov every 50 updates |
| `o.json` | O, SDP | Fixed overlap | `manual` | None |
| `c50.json` | C50, DiLoCo + SDP | Fixed overlap | `manual` | Nesterov every 50 updates |

All four use NCCL. With `manual`, the package performs the reductions itself.
O averages each shared gradient across the workers that own that parameter,
then clips the unique global gradient and applies AdamW. D50 and C50 use
local AdamW steps and exchange deltas at the outer update. Each worker keeps
its Adam moments. With the 60M settings, O and C50 use
`block_holders = [[0,1],[0],[1]]`, so each worker owns 49,090,944 of the
59,299,968 unique parameters. Evaluation assembles all three blocks.

The separate examples in `configs/` illustrate other architectures and data recipes.

| File | Model and corpus | Workers |
|---|---|---|
| `r_wikitext.json` | Tiny LM, WikiText | One full replica on one GPU |
| `r_c4.json` | Eight blocks, width 256, context 512; bounded C4 English prefix | One full replica on one GPU |
| `c8_local.json` | Six blocks, width 192, context 256; your JSONL files | Three explicitly assigned overlapping workers |
| `../example.json` | Tiny C32/WikiText settings | Four CUDA workers |

The single-GPU R examples above use a batch of eight sequences on one worker. The historical
four-worker setup uses two sequences each. This preserves total sequences per
step, but changing context changes targets/compute per step. A one-worker R has
no peer training-reduction traffic, so it is a local reference, not a four-worker
communication baseline. The 64-step examples are short runs: their explicit default learning-rate
warmup lasts 128 steps. The schedule duration is independent of run.steps.

## Model architecture

```json
"model": {
  "kind": "lm",
  "model_size": "tiny",
  "n_layer": 8,
  "n_embd": 256,
  "n_head": 8,
  "position_encoding": "rope",
  "rope_theta": 10000.0,
  "norm": "rmsnorm",
  "activation": "swiglu",
  "linear_bias": false,
  "residual_init": "global_depth",
  "mlp_ratio": 4,
  "block_size": 512
}
```

| Key | Meaning |
|---|---|
| `kind` | `lm` (causal Transformer) or `residual` (MLP classifier) |
| `model_size` | `tiny` or `small`; supplies LM defaults before explicit overrides |
| `n_layer` | Any positive block count; defaults to six |
| `n_embd` | Residual-stream width throughout the model; defaults to 128/512 for LM or 32 for residual |
| `n_head` | Positive LM attention head count; divides `n_embd` when `head_dim` is omitted |
| `head_dim` | Optional positive head width; attention width is `n_head * head_dim`, independent of residual width |
| `position_encoding` | LM only. Select `rope` (default) or `learned` absolute positions. RoPE requires an even head dimension. |
| `rope_theta` | Positive finite rotary base, default 10,000. Ignored for learned positions. |
| `norm` | LM only. Select `rmsnorm` (default) or `layernorm` for both pre-norms and the final norm. |
| `activation` | LM only. Select `swiglu` (default) or `gelu`. |
| `linear_bias` | LM only. Enable biases on the QKV, attention output and both MLP projections. Defaults to `false`. The tied vocabulary head always has no bias. |
| `residual_init` | LM only. Use `global_depth` (default) or `standard` for both residual output projections. |
| `mlp_ratio` | Positive integer expansion for the reference GELU width, `n_embd * mlp_ratio`. SwiGLU uses the rule below. |
| `block_size` | Any positive LM context length, in tokenizer IDs (bytes by default); defaults to 128 |
| `layer_norm_eps` | Positive finite epsilon for either normalization, default 1e-5 |
| `vocab_size` | Must match dataset vocabulary: 256 for bytes, or `dataset.tokenizer.vocab_size` |
| `input_dim`, `output_dim` | Residual classifier features/classes; configurable, defaults 16/2; runner requires at least two classes |

The [DiLoCo catalog](diloco.json) supplies `common.model` to the comparison
generator. Per-size model fields override the common ones. To customize an
existing plan, edit its own `model` section. All methods in a matched comparison
should use the same choices. Omitted fields select the new defaults, including
in older JSON files. To select the previous LM architecture and initialization,
use these values in the model section.

```json
{
  "position_encoding": "learned",
  "norm": "layernorm",
  "activation": "gelu",
  "linear_bias": true,
  "residual_init": "standard"
}
```

Resuming a historical checkpoint still requires its exact source and plan.
The synthetic residual classifier retains LayerNorm and GELU.

RoPE rotates adjacent query and key channels in each head before causal attention.
The model builds one FP32 sine/cosine table and shares it across the active blocks.
The table is derived locally and excluded from checkpoints, optimizer state and
holder reductions. RMSNorm has a learned scale only. LayerNorm includes both a
scale and a shift, independent of the linear bias option.

The training factory seeds each tensor by its global name and the run seed.
With `global_depth`, `proj.weight` and `fc2.weight` use a normal distribution
with standard deviation `0.02 / sqrt(2 * n_layer)`. The two residual branches
per block give 0.00408248 for a 12-block model, including on a worker that owns
only six blocks. All other matrices use 0.02. With `standard`, the residual
projections also use 0.02. Normalization scales start at one and biases at zero.

SwiGLU packs gate and up weights into `fc1` and uses `fc2` for the down projection.
The hidden width is two thirds of the reference GELU width rounded up to a multiple
of 128 for model widths of 512 or more, or 8 for smaller models. The three matrices
use about as many parameters as the two GELU matrices. The FLOP estimate counts these matrix products
and omits elementwise operations such as gating, rotations and normalization.

| Catalog model | SwiGLU hidden width | Packed output width | Full parameters | Per GPU at 4 workers, 50% coverage |
|---|---:|---:|---:|---:|
| 150M | 2,432 | 4,864 | 151,181,184 | 89,927,040 |
| 400M | 4,096 | 8,192 | 388,929,024 | 219,041,280 |

These counts use the default architecture and balanced assignment. All LM
configurations retain pre-norm blocks, causal multi-head attention, tied input/output
embeddings and zero dropout. Skipped blocks preserve the residual width.

The corpus contains byte or SentencePiece IDs and does not contain a context length. A run with
context `T` views each split as non-overlapping segments of `T+1` IDs, taking
`segment[:-1]` as input and `segment[1:]` as targets. The same prepared corpus can
therefore be reused at contexts 128, 512, 2048, etc. Context changes the number
of usable segments and the evaluation target count; it does not trigger another
download. Text may cross document boundaries at the configured separator.

### Four-worker compute and communication

For the 16-sequence stress study see the [revised plan](RESEARCH_PLAN.md).
The [comparison generator](comparison.py) uses 512 sequences of 1,024 tokens per
worker, or 2,097,152 targets per step across four workers. At 50% balanced coverage,
each worker runs six blocks and each block has two holders. The table sums all
four workers. Bytes are **training NCCL operands per synchronization**. Multiply
by the number of completed synchronizations to compare equal step counts.

| Method | Steps per sync | 150M TFLOPs/step | 150M bytes/sync | 400M TFLOPs/step | 400M bytes/sync |
|---|---:|---:|---:|---:|---:|
| DDP (R) | 1 | 2,218.688 | 2,418,898,976 | 5,368.394 | 6,222,864,416 |
| DiLoCo (D50) | 50 | 2,218.687 | 2,418,898,944 | 5,368.391 | 6,222,864,384 |
| SDP (O) | 1 | 1,289.734 | 1,438,832,672 | 2,993.437 | 3,504,660,512 |
| Combined (C50) | 50 | 1,289.733 | 1,438,832,640 | 2,993.435 | 3,504,660,480 |

The 150M model rounds the hidden width up to 2,432. At width 896 the three
SwiGLU matrices use 114,688 more weights per block than the old GELU pair.
This outweighs the removed parameters in the full model. On a six-block worker
the removed position table and biases outweigh the extra weights. At width
1,536 the three matrices match the old pair's total size exactly.

[FLOP estimates](metrics.py) use two operations per multiply-add. For residual
width `d`, attention width `a`, SwiGLU hidden width `h` and context `T`, each
active block costs `8da + 6dh + 4Ta` per forward token under dense attention
accounting. The tied output projection adds `2d × vocab_size` once per token.
Training uses three times forward plus the existing AdamW and aggregation
estimates. Reports charge aggregation once per completed round. The table
amortizes that cost over the interval. Evaluation counts all 12 blocks once
per target even when workers split the monitor set.

The resolved NCCL plan gives `nccl_training_operand_bytes_per_round`. Each holder
contributes four bytes per synchronized FP32 parameter even with BF16 compute.
Single-owner blocks skip training reductions. R and O add one FP64 norm scalar
per worker. The socket alternative sends a tensor to the reducer and a mean
back for every additional holder, or eight bytes per parameter per additional
holder. The plan's `socket_training_payload_bytes_per_round` excludes framing
and control messages.

Monitoring is separate. The default socket snapshot sends four bytes per
unique full-model parameter. For partial `parallel_monitor` arms, rank 0
receives the missing FP32 weights from one holder per tensor and scores every
monitor segment on that worker. The payload per evaluation is
`4 * (P - P_i[0])` bytes. The aggregate NCCL operand count includes the send
and receive, twice that payload. Full replicas need no transfer. Monitor
tokens, FLOPs, operands and payload are diagnostics. Only training costs
enter stress-study comparisons. Hardware traffic is unmeasured.

## Worker membership and assignments

`experiment.workers` is a positive integer (default four). Provide exactly that
many `execution.devices`. Membership and assignment remain fixed for the run.
One worker is supported. R/D require every block on every worker.

Full replication:

```json
"experiment": {
  "arm": "R",
  "workers": 1,
  "assignment": {"strategy": "full"}
}
```

Cyclic assignment, with exactly two holders per non-shared block:

```json
"experiment": {
  "arm": "C8",
  "workers": 3,
  "assignment": {
    "strategy": "cyclic",
    "replicas": 2,
    "shared_blocks": [0, 7]
  }
}
```

This example requires eight model blocks. Shared indices are zero based. The
remaining blocks rotate their holder sets through worker ranks in global block
order. If omitted, `shared_blocks` is the first and last block (once if depth is
one). Set it to `[]` to avoid universally shared Transformer/MLP blocks. Input,
output, position embeddings, and final normalization always remain shared.

An explicit assignment provides one holder list per block, for example a
three-block, three-worker model:

```json
"assignment": {
  "strategy": "explicit",
  "block_holders": [[0, 2], [1], [1, 2]]
}
```

Each block needs at least one holder; ranks must be unique and in range. A worker
may skip any blocks; absent blocks are identity maps and allocate no parameters.
Irregular assignments can give workers different parameter counts. The resolved
plan reports `block_holders`, per-tensor `holders`, `P`, and `P_i` so the actual
layout is reviewable. Reductions use each tensor's holder count, not the total
number of workers.

The older `coverage` shorthand remains supported when `assignment` is absent.
For O/C/A it defaults to 0.5, selecting `ceil(coverage * workers)` holders per
interior block; R/D default to one. With four workers and six blocks, .5/.75/1
reproduce the prior masks. With three workers, .5 rounds up to two holders. Use
explicit `replicas` when that distinction matters. Do not specify both coverage
and assignment. Coverage is not a fraction of total parameters, and cyclic
layouts need not give equal block counts when depth and worker count differ.

## Dataset sources

Text sources default to UTF-8 byte IDs 0..255. The two-GPU C4 recipes specify
a pinned SentencePiece tokenizer explicitly. Dataset scripts, gated Hub authentication, arbitrary URLs,
automatic Hub subset discovery, and corpus mixtures are not implemented; select
public repository shard paths explicitly, or prepare local files.

The historical recipe remains available:

```json
"dataset": {"source": "wikitext"}
```

It downloads the pinned WikiText-2 raw train/validation files. Validation rows
are split halfway into tune and monitor. Existing verified WikiText byte caches
remain usable. Historical manifest fields describing 129-byte segments apply to
the original setup; current batching always derives its context from the model.

C4 and other public Hub datasets use explicit shard lists:

```json
"dataset": {
  "source": "huggingface",
  "path": "allenai/c4",
  "revision": "main",
  "format": "jsonl",
  "text_column": "text",
  "separator": "\n",
  "splits": {
    "train": {
      "files": ["en/c4-train.00000-of-01024.json.gz"],
      "max_documents": 100000,
      "max_bytes": 100000000
    },
    "monitor": {
      "files": ["en/c4-validation.00000-of-00008.json.gz"],
      "max_documents": 1000,
      "max_bytes": 5000000
    }
  }
}
```

These paths follow the [AllenAI C4 repository](https://huggingface.co/datasets/allenai/c4).
They select a prefix of specified English shards, not a representative random
sample or the whole corpus. Append more explicit files to select more shards.
No Hugging Face Python package is needed: the reader streams text/JSONL over
HTTPS, including gzip, and stops parsing at the selected document/byte limit.
Parquet requires staging one complete shard on temporary disk before reading
record batches; a row limit does not avoid that shard download.

A branch or tag is resolved to a commit before fetching shards. The manifest
records that commit and hashes of the exact prepared bytes. Reusing an existing
cache is offline and requires a matching recipe. For reproducible preparation in
a new directory, put the recorded commit in `revision` instead of `main`.

For your own files, use:

```json
"dataset": {
  "source": "local",
  "format": "jsonl",
  "text_column": "content",
  "splits": {
    "train": {"files": ["./raw/train.jsonl", "./raw/more-train.jsonl"]},
    "monitor": {"files": ["./raw/validation.jsonl"]}
  }
}
```

Supported formats are `text` (one document per line), `jsonl` (one JSON object per
line), and `parquet` (string column). Text/JSONL can end in `.gz`. File lists are
ordered and explicit, without globs. Train and monitor are required; tune and
holdout are optional. The official test split is never selected automatically.

Every split accepts `offset` (document rows to skip), `max_documents`, and
`max_bytes`. Defaults are offset zero and unlimited document/byte counts. Limits
apply across the ordered files, and separators count toward byte limits. A byte
limit may truncate the final UTF-8 document at an arbitrary byte; byte IDs remain
valid. Missing/non-string text fields fail preparation. Configured source ranges
cannot overlap across splits; this does not perform content deduplication.

Preparation publishes a complete cache only after successful reads. Local source
hashes are checked for changes during preparation. The runtime verifies cached
bytes, then memory-maps them. A cache with a different recipe must use a different
`data_root`. Prepared files are independent of model width, depth, context, and
worker count.

`dataset.cache_layout` defaults to `flat`. Set it to `sharded` for a large
explicit local/Hub recipe: each source file produces a separately hashed packed
file, and `manifest.json` is published only after every selected split finishes.
Interrupted preparation requires `prepare-data --resume-data`; completed shards
are verified and reused, and the interrupted source shard is rebuilt. The
recipe and resolved source revision cannot change on resume. The default free
disk reserve is 10 GiB, adjustable with `--min-free-bytes` for preparation.
This checks visible filesystem space, not a provider quota hidden from the container.

Shards form one logical token sequence. Contexts may cross shard boundaries;
only the tail of the complete split is discarded. Each stream keeps at most
eight shard mappings open. Every launch, including resume, hashes the whole
cache once before reserving its training allocation. Workers use that verified
manifest and reject subsequent file-identity changes. Verification time is
reported separately as `data_verification_seconds`; it is outside the supervised
seconds/RSS ledger. See [FULL_C4.md](FULL_C4.md) for the larger-data workflow.

`run.allow_data_reuse` defaults to `true` for existing configurations. Set it to
`false` to reject a planned run whose total updates exceed one complete epoch
of global batches. This validates the full planned step count on resume too.
It does not change the sampler or dynamically shorten a run. Preparing an
optional `holdout` does not evaluate it: training evaluates `monitor` only.
A separately gated final evaluation is available through
`python -m osp_gpu.final_evaluation`; see [FINAL_EVALUATION.md](FINAL_EVALUATION.md).

## Batching and evaluation

`training.batch_size` is per worker (LM default two; residual default sixteen).
Total prediction targets per LM step are:

```
workers * batch_size * model.block_size
```

Worker ranks take disjoint positions in the same deterministic epoch permutation.
The final incomplete global batch is dropped each epoch. The default sampler
uses a full segment permutation, preserving the original ordering, but its index
array scales with corpus size. For larger corpora set:

```json
"training": {
  "seed": 7,
  "lr": 0.001,
  "batch_size": 8,
  "shuffle_block_segments": 65536
}
```

Block shuffling permutes blocks and segments within blocks. It retains at most
two segment-block permutations plus the much smaller block-order array. This is
not the same distribution as a full uniform shuffle; keep the sampler unchanged
when comparing arms. Both samplers derive a batch from seed/epoch/step/rank, so
restart does not depend on replaying earlier batches.

`execution.evaluation_segments` selects the fixed monitor prefix (any positive
count, subject to available data). `evaluation_batch_size` controls evaluation
memory independently of training batch size; its default is sixteen LM sequences.
Evaluation targets are `evaluation_segments * block_size`. The launcher checks
training/evaluation capacity before creating workers. Larger context increases
attention memory; adjust batch sizes explicitly. Precision remains FP32/math SDPA.

Residual fixtures support `dataset: {"source": "synthetic", "train_examples":
4096, "validation_examples": 1024}`. Features follow `input_dim`; binary labels
retain the original rule, while more classes use a fixed seeded linear teacher.
These fixtures are for correctness, not corpus-quality claims.

## Learning rate, optimizer, and clipping

All runnable example files expose these controls in `training`. The `diloco.json`
preset catalog exposes the same settings in `common.training`, shared by its three
variants. The catalog is metadata, not a runnable run specification. The
preliminary JSON files and `python -m osp_gpu.comparison` turn those dimensions
into runnable specifications with an explicit tokenizer, data recipe, and limits.

```json
"training": {
  "seed": 7,
  "lr": 0.001,
  "batch_size": 8,
  "optimizer": {
    "type": "adamw",
    "betas": [0.9, 0.95],
    "eps": 1e-8,
    "weight_decay": 0.1,
    "vector_weight_decay": 0.0
  },
  "lr_schedule": {
    "type": "cosine",
    "warmup_steps": 128,
    "decay_steps": 2048,
    "min_lr_ratio": 0.1
  },
  "grad_clip_norm": 1.0,
  "outer_optimizer": null,
  "compute_schedule": null
}
```

`lr` is the peak inner learning rate. `optimizer` currently supports AdamW only.
Betas must be in [0, 1), epsilon must be positive, and decay values nonnegative.
`weight_decay` applies to tensors with two or more dimensions; vector/bias/norm
parameters use `vector_weight_decay`. Optimizer moments stay local to each worker.
FP32, non-fused, non-foreach execution remains fixed for the existing state checks.

`lr_schedule.type` supports `cosine`, `linear`, and `constant`. All support linear
warmup, which can be disabled with `warmup_steps: 0`. `decay_steps` is the completed
update at which cosine/linear reaches its floor, including the warmup period;
it is not the number of steps after warmup. It must exceed `warmup_steps`.
The floor is `training.lr * min_lr_ratio`, with ratio in [0, 1], and remains
constant after the decay endpoint. The constant schedule holds the peak after
warmup and does not use the decay shape or floor ratio.

With the defaults, update 1 uses lr/128, update 128 reaches lr, and update 2048
reaches lr/10. Learning rates are calculated for every inner update, including
inside D/C/A synchronization intervals. `run.steps` only limits execution;
it does not resize the schedule.

For compute-normalized scheduling, `compute_schedule` can instead be a dictionary
with positive integer `budget` and `per_step`. A completed update count `s` maps
to `s * per_step * decay_steps / budget` schedule units. Warmup therefore occupies
`warmup_steps / decay_steps` of the compute budget. Constant schedules use this
same mapping for their warmup. The caller supplies consistent compute estimates.

`grad_clip_norm` is a positive finite global-norm threshold, or null to disable
clipping. R/O apply it to the unique holder-averaged gradient before AdamW; D/C/A
apply it locally before each inner AdamW step. Disabling clipping does not disable
nonfinite-gradient checks.

For D/C, configure the outer optimizer alongside the inner settings:

```json
"outer_optimizer": {
  "type": "nesterov",
  "lr": 0.7,
  "momentum": 0.9
}
```

With averaged reference-minus-local delta `delta`, the update is
`b_next = momentum * b + delta`, then
`x_next = reference - lr * (delta + momentum * b_next)`.
The outer learning rate is constant; the inner LR schedule does not apply to it.
Its lr must be positive and momentum in [0, 1). R/O require outer_optimizer=null.
A permits only `{"type": "average", "lr": 1.0, "momentum": 0.0}`, preserving
endpoint averaging. Omitted settings expand to these original defaults.

Unknown hyperparameter keys fail validation. The resolved run.json/report/checkpoint
configuration records effective defaults and overrides. Restart validation uses
the configured LR schedule and optimizer groups; changing these settings rejects
an exact resume. The DiLoCo catalog values are copied from current osp_gpu defaults,
not asserted to reproduce the paper's training hyperparameters.

## Prepare, inspect, and launch

From the repository root, with the package dependencies installed:

```sh
python -m osp_gpu prepare-data --config osp_gpu/configs/r_c4.json
python -m osp_gpu validate --config osp_gpu/configs/r_c4.json
python -m osp_gpu run --config osp_gpu/configs/r_c4.json --output ./runs/r-c4
```

`validate` checks configuration and prints shapes/assignments without constructing
models, contacting dataset servers, or initializing CUDA. `prepare-data` reads
sources and writes corpus files; it does not execute a model. `run` validates the
prepared bytes and capacity, then begins the bounded allocation. Dataset
preparation is separate from the run's seconds/RSS ledger.

Use either `--output PATH` for an exact run path or
[`--experiment-dir DIR`](README.md#timestamped-run-directories) for a fresh
subdirectory named by method and UTC timestamp. Resume using the exact path
with `--output`. This does not change the configured session limit.

The [TensorBoard options](README.md#tensorboard) are per-session CLI flags.
Logging is off by default. Use `run --tensorboard` with an optional
`--tensorboard-dir ROOT` to group runs by the output parent and resolved method.
Keep these options out of the JSON specification.

For multiple logical workers on one GPU, repeat `cuda:0`, choose socket transport,
and set `concurrent=false`. For NCCL, provide a distinct CUDA index per worker.
The number of devices must equal `experiment.workers`. Evaluation may share a
worker GPU at a paused boundary but needs temporary full-model memory.

R/O/D/C/A recurrences are unchanged; the original optimizer and schedule values
remain defaults and are now configurable under training. Run step and
observation limits must end on synchronization boundaries. Checkpoints and ledgers
now use format 4 and bind architecture, assignment, data recipe/bytes, batch and
sampling settings, source, and environment. Earlier checkpoints are not silently
converted. Historical study records and frozen revisions remain unchanged.


## Tokenized corpora and accumulated GPU batches

The single-GPU examples use bytes. `preliminary_r_c4.json`, `preliminary_d50_c4.json`,
`preliminary_o_c4.json`, and `preliminary_c50_c4.json` use a pinned
32,000-piece C4 tokenizer. See [PRELIMINARY.md](PRELIMINARY.md) for their
paper correspondence, user-approved adaptations, and bounded run protocol.

Generic local/Hub datasets can include `dataset.tokenizer` with exactly these
fields: `type: "sentencepiece"`, an HTTPS `url`, artifact `sha256`, `vocab_size`,
and boolean `add_eos`. Preparation downloads and verifies the artifact, checks its
actual vocabulary, encodes documents, and optionally appends EOS after each.
The default byte recipe is unchanged. The historical WikiText shortcut stays
byte-only; use explicit WikiText shards for tokenization.

`max_bytes` still caps selected **source UTF-8 bytes**, including separators;
it does not mean token count or token-cache file size. A final partial document
is decoded with an incomplete UTF-8 suffix discarded, then tokenized. The manifest
records this truncation. Storage is little-endian uint16 for vocabularies up to
65,536 and uint32 above that. Context is applied later by `data.Stream`. Changing
tokenizer, EOS behavior, source selection, or revision requires a different cache.
Training never downloads a tokenizer or corpus. Evaluation reports nats/token
and perplexity for tokenized data, without mislabeling them bits/byte.

`training.batch_size` is the effective sequences per worker per optimizer step.
`training.microbatch_size` defaults to 8 for language models, capped at the
effective batch size. Explicit values are honored. Synthetic residual fixtures
default to the whole batch. Smaller microbatches accumulate
sample-weighted mean gradients; a smaller last microbatch receives proportionally
less weight. For batch 512 and microbatch 8 there are 64 forward/backward passes,
then one clipping operation and one AdamW update. Warmup and H count optimizer
steps, not microbatches. R/DDP synchronizes only the final accumulated backward.
O reduces accumulated gradients among holders once per update. D/C/A do all
accumulation locally and synchronize at their H-step boundaries.

`execution.precision` accepts `float32` (default) or `bfloat16`. BF16 uses autocast
for computation; parameter storage, gradients, Adam states, and synchronization
remain FP32. `execution.attention_backend` accepts `math` (default) or `flash`;
flash requires BF16 and CUDA training/evaluation devices. The runner retains
strict deterministic-algorithm settings and fails on unsupported kernels.

`execution.gradient_backend` accepts `manual` (default) or `ddp`. DDP is available
only for full-model R with NCCL and concurrent workers on distinct GPUs. It wraps
the existing model without changing checkpoint names or weight ties. Its standard
averaging hook records bucket operand volume. This is not a physical wire-byte
measurement, and startup broadcasts are outside the recorded training scope.

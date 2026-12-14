# Four matched GPU configurations for English C4

The generator builds four configurations for one host with a configurable GPU count. Generating
a configuration does not download data or launch training. The historical
[preliminary results](reports/preliminary_c4/README.md) cover only R, D50, and
C50 on a small prefix. The longer runs below are examples.

All commands below are for the existing **Linux GPU server**, from
`/workspace/diloco_research`, using `/workspace/osp-env/bin/python`. Do not
prepare C4 or execute models on the Mac. Use the Blackwell environment described
in [PRELIMINARY.md](PRELIMINARY.md). Preserve the preliminary output ledgers and
checkpoints; new studies use new data/output directories.

For an existing plan and prepared cache, see the
[Makefile quick start](README.md#makefile-quick-start). The default is the
400-step screening study. Preview the full C4 command with
`make -n diloco STUDY=full-c4-60m-seed7` before choosing the longer run.

## Set up Vast.ai and prepare full C4

Connect with `ssh vastai`. In a persistent shell on the server, run

```sh
cd /workspace/diloco_research
make venv
df -h /workspace
make download-c4
```

`make venv` uses `uv` to create `/workspace/osp-env` if absent and install and
check the pinned Blackwell dependencies even if the environment already exists.
For subsequent manual Python commands, run `source /workspace/osp-env/bin/activate`.

`make download-c4` includes the environment setup and needs no study plan.
It streams all 1,024 English training shards and the project's 8 MiB samples
for monitor, tune and holdout into a tokenized cache at
`/workspace/osp-data/c4-full`. The same cache works for all model sizes.
Allow space for the cache and checkpoints. Rerun the target after interruption
to verify and reuse completed shards. A finished cache has a `manifest.json`.
The default `SHARD_WORKERS=auto` uses up to 16 CPU processes based on CPU
affinity, with four SentencePiece threads per worker. After the first nonempty
training shard, workers stream and tokenize whole training shards concurrently.
The parent commits receipts in source order and logs cumulative progress. Capped
splits and document offsets keep the serial reader. A restart rechecks the
completed prefix and rebuilds any work without a committed receipt.

Use `make download-c4 SHARD_WORKERS=8 TOKENIZER_THREADS=4` to set explicit
limits or `SHARD_WORKERS=1` for serial processing. Worker counts can change
on resume. To relocate the cache, set `C4_ROOT=/path/to/c4-full` and use
that path for `--data-root` when generating full plans.

## Balanced SDP and combined assignments

Generate one matched 150M comparison for four GPUs with two copies of every
Transformer block. This command writes JSON files only.

```sh
python -m osp_gpu.comparison --stage screening --model-scale 150M \
  --workers 4 --coverage 0.5 --sync-interval 50 --steps 100 --seconds 3600 \
  --data-root /workspace/osp-data/c4-screening \
  --output /workspace/osp-plans/screening-150m-4gpu-p50-h50
```

The generator writes the same explicit `block_holders` to `o.json`, `c50.json`
and the comparison manifest. It checks that SDP and combined resolve to identical
tensor owners before writing. Each GPU holds six of twelve blocks, each GPU pair
shares two, and every consecutive pair of blocks trains together on one GPU.
The embeddings, tied head and final normalization stay on every GPU. DDP and
DiLoCo use all twelve blocks on every GPU.

* `--workers` defaults to 2 and assigns consecutive CUDA indices starting at 0.
  With 512 sequences per worker and 1,024 targets per sequence, four GPUs use
  2,097,152 targets per step. Check the prepared cache capacity for the chosen step count.
* `--coverage` defaults to 0.5. Both the copies per block and blocks per GPU
  must be integers. Four GPUs and twelve blocks support 0.25, 0.5, 0.75 or 1.
  Every block, including the first and last, uses the same coverage. The only
  compatibility exception is the three-block 60M model on two GPUs with coverage
  omitted, which retains the checked-in assignment. Explicit 0.5 fails for that shape.
* `--sync-interval` defaults to 50. For example, 100 generates `d100.json`
  and `c100.json` alongside `r.json` and `o.json`. The step count must be a
  multiple of the interval. All four arms use the same evaluation and checkpoint
  grid, rounded up to synchronization boundaries. The assignment is independent
  of the training seed, stage and interval.

The [assignment generator](balanced.py) repeats all possible holder groups when
they fit. For leftover blocks it keeps replication and workload exact and uses
local swaps to reduce pairwise imbalance. This heuristic does not guarantee an
optimal pair distribution. The [two-GPU tuning presets](reports/methods_5090/README.md)
remain specific to two devices. Use the standard runner for four-GPU plans.

## Full English C4 on two GPUs

Connect using `ssh vastai`. In a persistent shell on the server, generate a
fresh bundle with the following commands. If the bundle already exists, reuse
it or choose a new output directory.

```sh
cd /workspace/diloco_research
source /workspace/osp-env/bin/activate
plan=/workspace/osp-plans/full-c4-60m-seed7
python -m osp_gpu.comparison --stage full --model-scale 60M --seed 7 \
  --steps 88000 --seconds 864000 \
  --data-root /workspace/osp-data/c4-full --output "$plan"
python -m osp_gpu validate --config "$plan/c50.json" > "$plan/c50-resolved.json"
df -h /workspace
```

The example gives each arm a ten-day supervised time cap. Choose a cap for your
allocation before training. Preparation and data verification are timed separately.
A timeout marks an attempt failed. A clean pause at a synchronization boundary
can resume with the same config, output directory, and `--resume`.

After checking quota and allowing space for the packed cache and checkpoints,
prepare the corpus once. Then launch only the desired arm. This example starts
DiLoCo + SDP.

```sh
python -m osp_gpu prepare-data --config "$plan/c50.json" --tokenizer-threads 12
python -m osp_gpu run --config "$plan/c50.json" \
  --output /workspace/osp-runs/full-c4-60m-seed7/c50
```

The runner starts both GPU workers itself. For another arm, change both the
config filename and output directory suffix using this table. Keep the same
prepared cache.

| Method | File | Output suffix | Synchronization |
|---|---|---|---|
| Baseline DDP | `r.json` | `r` | Native DDP averages full gradients each update |
| DiLoCo only | `d50.json` | `d50` | Full-model deltas every 50 updates |
| SDP only | `o.json` | `o` | Gradients among holders each update |
| DiLoCo + SDP | `c50.json` | `c50` | Deltas among holders every 50 updates |

All four share seed 7, the T5-small SentencePiece vocabulary of 32,000 pieces,
an EOS after each document, and BF16 FlashAttention with FP32 parameters and
optimizer state. The three-block Transformer uses residual width 896, 16 heads
of width 64, RoPE, RMSNorm and SwiGLU with hidden width 2,432.
R and D50 replicate all 59,299,968 parameters.
O and C50 share block 0 and the input/output components. GPU 0 additionally
owns block 1 and GPU 1 owns block 2, giving 49,090,944 parameters per worker.

Each worker accumulates 64 microbatches of eight sequences and applies AdamW
once per update. The peak learning rate is 0.0004, with 1,000 warmup updates and
cosine decay to 0.00004 at update 88,000. Matrix weight decay is 0.1 and the
gradient clipping threshold is 1. D50 and C50 apply outer Nesterov with learning
rate 0.7 and momentum 0.9. O and R have no outer optimizer.

### How much data does a run consume?

`--stage full` selects **all 1,024 English training shards**. The step count
controls how much training actually reads. Each update predicts
2 × 512 × 1,024 = 1,048,576 target tokens across both workers. At 88,000 updates,
that is 92,274,688,000 targets and 1,760 D50/C50 synchronizations. This example
follows the configured LR horizon. The number of updates in one pass depends
on the token count after preparation.

For the largest matched run within one pass, calculate the number of complete
50-update rounds from the manifest. Each sequence uses 1,025 stored IDs to
predict 1,024 targets. The sampler discards incomplete batches, and the matched
comparison rounds down to the last common synchronization boundary.

```sh
python - <<'PY'
import json
from pathlib import Path
manifest = json.loads(Path('/workspace/osp-data/c4-full/manifest.json').read_text())
tokens = manifest['splits']['train']['tokens']
steps = tokens // (1025 * 512 * 2 * 50) * 50
print(f'{tokens:,} stored training IDs, {steps} usable updates, {steps // 50} outer rounds')
PY
```

Use that number for `--steps` in a fresh bundle and adjust the time cap before
launch. This reuses the full cache. Changing the step limit leaves the LR
schedule unchanged, so later updates beyond 88,000 hold the LR floor. The
generator disables training data reuse. A plan exceeding one epoch fails the
capacity check before a run is reserved.

## Bounded screening comparison

The checked-in `configs/screening_c4/` bundle proposes 400 updates and at most
one supervised hour per arm. Recreate it in a new directory with:

```sh
python -m osp_gpu.comparison --stage screening --steps 400 --seconds 3600 \
  --data-root /workspace/osp-data/c4-screening \
  --output /workspace/osp-plans/screening-400
```

The generator writes the four arm files and a `comparison.json` manifest with
their hashes. It refuses to overwrite a nonempty directory. Validate a file
without constructing a model using the following command.

```sh
python -m osp_gpu validate --config /workspace/osp-plans/screening-400/r.json
```

Every arm has the same full model, tokenizer, dataset, seed, per-worker batch,
inner optimizer, LR horizon, precision, context, and evaluation prefix.

| Setting | Screening | Full-data recipe |
|---|---|---|
| Training source | Ordered shards 0, 256, 512, 768; global 2 GiB selected-text cap | All 1,024 English training shards; no text cap |
| Source revision | `1588ec454efa1a09f29cd18ddd04fe05fc8653a2` | Same pinned revision |
| Monitor/tune/holdout | Separate validation shards 0/1/2; 8 MiB selected text each | Same separate selections |
| Monitoring | 1,024 segments = 1,048,576 target tokens; every 50 updates | Same prefix; every 1,000 updates |
| Checkpoints | At the planned endpoint | Every 10,000 updates, plus endpoint/clean pause |
| Session limit | One | Four sessions total including any explicit resumes |
| Data cycling | Rejected if the planned step count exceeds one global-batch epoch | Same |

The screening byte limit applies across the ordered files: reaching it may stop
before all four listed source files are read. It is a selected-text budget, not
a packed-file size or token count. Final counts come from the prepared manifest.
The no-reuse check fails before allocating a run if the selection is too small;
expand the recipe in a new cache instead of silently recycling it.

The screening bundle uses the same model, batch sizes, and synchronization
intervals as the full-data bundle.
The existing 1,000-update warmup and 88,000-update LR horizon are unchanged.
A 400-update comparison remains inside warmup and cannot establish final quality.
Block shuffling uses blocks of 65,536 segments to bound permutation memory;
all arms share this setting. It differs from the preliminary full permutation.

Choose step counts divisible by 50. The optional `--seed` defaults to 7.
`--model-scale 150M` or `400M` selects the other paper-listed dimensions for
**all four arms**. Those larger models have not passed a memory/throughput gate
on this host. Their fixed O/C assignment shares the first/last blocks and
alternates the ten interior blocks, giving seven blocks per worker. This mask
is a declared experimental choice, not a result established by the papers.

## Prepare a resumable cache

Check actual allocated quota and available space before a large preparation.
The packed cache needs two bytes per token ID plus metadata and space for
checkpoints. Full-C4 storage and preparation time have not been measured here.

After selecting the preparation scope:

```sh
python -m osp_gpu prepare-data --config /workspace/osp-plans/screening-400/r.json
```

`cache_layout="sharded"` streams each gzip source into a packed token file.
It does not retain a second complete copy of the raw corpus. Each completed
source gets a content hash and receipt. Only the final `manifest.json` makes
the entire cache usable for training. Source revision, tokenizer hash, file
order, limits, and counts are recorded.

### Parallel SentencePiece tokenization

Sharded SentencePiece preparation automatically uses up to 12 available CPU
threads. To set the limit explicitly for a DDP plan, run the following from
the repository root after generating the plan.

```sh
/workspace/osp-env/bin/python -m osp_gpu prepare-data \
  --config /workspace/osp-plans/full-c4-60m-seed7/r.json \
  --tokenizer-threads 12
```

Use `--tokenizer-threads 1` for serial encoding. The thread limit appears
on stderr when preparing new data. A complete, matching cache is reused.
You can change the thread count with `--resume-data` without changing the
cache identity or invalidating completed shards.

SentencePiece encodes up to 1,024 documents or 4 MiB of selected UTF-8 text
at a time. A larger document runs alone. Results are written in source
order with the configured separator, EOS policy and selection limits.
This affects CPU preparation only. Both model sizes can read the same cache.

### Resuming an interrupted preparation

If preparation is interrupted, keep its directory and resume using the same
configuration. For the full-data example above, use the first command. The
second is the equivalent for screening.

```sh
python -m osp_gpu prepare-data --config "$plan/c50.json" --resume-data
python -m osp_gpu prepare-data --config /workspace/osp-plans/screening-400/r.json --resume-data
```

Completed parts are verified and reused. The unfinished source is streamed and
tokenized again. Recipe changes or corrupt completed parts cause an error;
they are not silently accepted. There is no automatic retry after a host
resource failure. A default 10 GiB free-space reserve is checked during writing;
`--min-free-bytes` can set a larger reserve. It is not a guarantee against hidden
provider quotas or unrelated processes consuming storage.

The reader treats packed shards as one token sequence and can create contexts
across file boundaries. No per-shard context tail is lost. Each split keeps at
most eight mappings open. Reusing a cache with another context changes batching,
not tokenization. A new/resumed launch hashes all corpus files once, then passes
the verified manifest to workers and the evaluator. File-identity checks detect
later replacements or modifications. Hash time is reported separately from
supervised training time.

## Launch one authorized arm at a time

For [optional TensorBoard tracking](README.md#tensorboard), append `--tensorboard`
to each desired `run` command. The examples below share the event group
`/workspace/osp-tensorboard/screening-400/` with a separate directory for each
method. Include the flag again for any clean resume. No configuration edits
are needed.

These are independent commands for the screening bundle. Choose one arm at a time.

```sh
python -m osp_gpu run --config /workspace/osp-plans/screening-400/r.json --output /workspace/osp-runs/screening-400/r
# Inspect completion, losses, memory, and accounting before proceeding.
python -m osp_gpu run --config /workspace/osp-plans/screening-400/d50.json --output /workspace/osp-runs/screening-400/d50
python -m osp_gpu run --config /workspace/osp-plans/screening-400/o.json --output /workspace/osp-runs/screening-400/o
python -m osp_gpu run --config /workspace/osp-plans/screening-400/c50.json --output /workspace/osp-runs/screening-400/c50
```

Freeze source, data manifest, configs, and comparison rules first. Record
tokens, compute, elapsed time, memory, evaluation/checkpoint costs, and failures
alongside communication. NCCL operand counts remain tensor volume, not measured
physical link bandwidth. Full-data access also does not mean the run consumed
every training token.

Preparation supports a distinct `holdout`, but the training loop only evaluates
`monitor`. Use the separate [final-evaluation workflow](FINAL_EVALUATION.md) only
after the prospective study protocol selects its checkpoint. A reviewed Q study
is still required before making equal-quality savings claims. Follow
[SCALING_PLAN.md](SCALING_PLAN.md) for those research gates.

Checkpoint provenance includes runtime source bytes. The data-path additions
change those bytes, so use the frozen preliminary revision for preliminary
checkpoint continuation. Current generated studies start a new source freeze.
The historical artifact verifier can inspect old hashes with
`--source-revision fb20430ab5b8e04bbd1868f3c33bfd872157f4d6` without loading models.

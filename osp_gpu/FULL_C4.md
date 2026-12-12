# Preparing matched comparisons on larger C4 selections

The R/D50/C50 preliminary checks completed; see their
[measured results](reports/preliminary_c4/README.md). The next configurations
are proposals for a bounded comparison, followed by a separately gated full-C4
study. Generating a configuration does not download data or launch training.
The user has requested verification only; do not execute these longer runs.
The central quality/communication question is still open.

All commands below are for the existing **Linux GPU server**, from
`/workspace/diloco_research`, using `/workspace/osp-env/bin/python`. Do not
prepare C4 or execute models on the Mac. Use the Blackwell environment described
in [PRELIMINARY.md](PRELIMINARY.md). Preserve the preliminary output ledgers and
checkpoints; new studies use new data/output directories.

## Generate configurations for review

The checked-in `configs/screening_c4/` bundle proposes 400 updates and at most
one supervised hour per arm. Recreate it in a new directory with:

```sh
python -m osp_gpu.comparison --stage screening --steps 400 --seconds 3600 \
  --data-root /workspace/osp-data/c4-screening \
  --output /workspace/osp-plans/screening-400
```

The generator writes `r.json`, `d50.json`, `c50.json`, and `comparison.json` with
their hashes. It refuses to overwrite a nonempty directory. Validate a file
without constructing a model:

```sh
python -m osp_gpu validate --config /workspace/osp-plans/screening-400/r.json
```

Every arm has the same full model, tokenizer, dataset, seed, per-worker batch,
inner optimizer, LR horizon, precision, context, and evaluation prefix. R uses
native DDP; D50 synchronizes full-model deltas every 50 updates; C50 synchronizes
holder deltas with fixed whole-block subnetworks. This repository's O mode is
synchronous subnetwork training, not DiLoCo.

| Setting | Screening | Full-data recipe |
|---|---|---|
| Training source | Ordered shards 0, 256, 512, 768; global 2 GiB selected-text cap | All 1,024 English training shards; no text cap |
| Source revision | `1588ec454efa1a09f29cd18ddd04fe05fc8653a2` | Same pinned revision |
| Monitor/tune/holdout | Separate validation shards 0/1/2; 8 MiB selected text each | Same separate selections |
| Monitoring | 1,024 segments = 1,048,576 target tokens; every 50 updates | Same prefix; every 1,000 updates |
| Checkpoints | At the planned endpoint | Every 10,000 updates, plus endpoint/clean pause |
| Session limit | One | Four explicitly resumed sessions within the total time cap |
| Data cycling | Rejected if the planned step count exceeds one global-batch epoch | Same |

The screening byte limit applies across the ordered files: reaching it may stop
before all four listed source files are read. It is a selected-text budget, not
a packed-file size or token count. Final counts come from the prepared manifest.
The no-reuse check fails before allocating a run if the selection is too small;
expand the recipe in a new cache instead of silently recycling it.

Defaults retain the nominal 60M model (59,905,024 actual parameters), 1,024-token
context, two workers, 512 sequences per worker, microbatches of two, and H=50.
The existing 1,000-update warmup and 88,000-update LR horizon are unchanged.
A 400-update comparison remains inside warmup and cannot establish final quality.
Block shuffling uses blocks of 65,536 segments to bound permutation memory;
all arms share this setting. It differs from the preliminary full permutation.

To generate a full-data recipe with an explicit budget, first set the chosen
`FULL_STEPS` and `FULL_SECONDS` in the server shell, then run:

```sh
python -m osp_gpu.comparison --stage full --steps "$FULL_STEPS" --seconds "$FULL_SECONDS" \
  --data-root /workspace/osp-data/c4-full \
  --output /workspace/osp-plans/full-c4
```

Choose step counts divisible by 50. The optional `--seed` defaults to 7.
`--model-scale 150M` or `400M` selects the other paper-listed dimensions for
**all three arms**. Those larger models have not passed a memory/throughput gate
on this host. Their fixed C assignment shares the first/last blocks and
alternates the ten interior blocks, giving seven blocks per worker. This mask
is a declared experimental choice, not a result established by the papers.

## Prepare a resumable cache

Check actual allocated quota and available space before a large preparation.
The container currently exposes about 796 GiB free; this alone does not prove
full-C4 tokens, checkpoints, and working space will fit. Measure representative
shards and retain uncertainty in the estimate before selecting the full-data
stage. No full-C4 preparation has been performed by this change.

After selecting the preparation scope:

```sh
python -m osp_gpu prepare-data --config /workspace/osp-plans/screening-400/r.json
```

`cache_layout="sharded"` streams each gzip source into a packed token file.
It does not retain a second complete copy of the raw corpus. Each completed
source gets a content hash and receipt. Only the final `manifest.json` makes
the entire cache usable for training. Source revision, tokenizer hash, file
order, limits, and counts are recorded.

If preparation is interrupted, preserve its directory, resolve the interruption,
and resume explicitly:

```sh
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

These commands show the intended workflow after the next budget is selected;
they have not been executed for the screening bundle:

```sh
python -m osp_gpu run --config /workspace/osp-plans/screening-400/r.json --output /workspace/osp-runs/screening-400/r
# Inspect completion, losses, memory, and accounting before proceeding.
python -m osp_gpu run --config /workspace/osp-plans/screening-400/d50.json --output /workspace/osp-runs/screening-400/d50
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

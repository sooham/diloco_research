# Two-RTX-5070 C4 execution checks — 2026-12-10

All three runs completed and their checkpoint file hashes verified. The combined
path works, but these observations do **not** establish better pretraining or
less communication to equal quality. At 50 updates C50 submitted fewer NCCL
operand bytes than D50 and used less compute/memory, while its early full-model
monitor loss was worse by **0.080495 nats/token**.

Runtime source: `fb20430ab5b8e04bbd1868f3c33bfd872157f4d6`, pushed to
`sooham/main` before the C4 runs. Subsequent development on main changes runtime
files; use this frozen revision for these checkpoints. Every code change is confined to `osp_gpu`.
No C4 corpus or model execution took place on the Mac. Checkpoints remain on
the server; only source, configuration, logs, and metadata are recorded here.

## Observations

All arms used the same 59,905,024-parameter full Transformer definition, seed,
tokenizer, corpus, sampling, effective batch, BF16 computation, and inner
optimizer/schedule. Initial full-model monitor loss was exactly
10.5489501953125 nats/token in all three runs.

| Arm | Local updates per worker | Synchronizations | Final monitor loss | Supervised seconds | Target tokens consumed | Peak allocated GPU memory per worker, GB |
|---|---:|---:|---:|---:|---:|---:|
| R, native DDP | 4 | 4 | 10.493595 | 45.724 | 4,194,304 | 2.397 |
| D50, pure DiLoCo | 50 | 1 | 8.507981 | 313.324 | 52,428,800 | 2.637 |
| C50, combined | 50 | 1 | 8.588476 | 267.618 | 52,428,800 | 2.304 |

The supervised total is **626.665 seconds**, excluding setup, data preparation,
and correctness fixtures. The preset caps were 300/900/900 seconds; no run used
a retry. Each wrote a complete checkpoint. No memory-limit failures were
reported, and roughly 796 GiB remained visible on the container filesystem.
The rental remains running; GPU training processes have exited.

Memory entries are individual worker PyTorch allocator peaks, not simultaneous
whole-device peaks. A separate full-model evaluator time-shared GPU 0 and peaked
at 0.658 GB allocated. The hardware has no NVLink in its reported topology and
CUDA peer access was reported unavailable in both directions. The actual NCCL
transport path was not profiled. See [hardware.json](hardware.json).

| Arm | NCCL operand bytes, summed over ranks | Socket application bytes | Estimated training FLOPs |
|---|---:|---:|---:|
| R | 1,916,960,832 | 480,171,828 | 1.64185 × 10^15 |
| D50 | 479,240,192 | 480,128,397 | 2.05232 × 10^16 |
| C50 | 317,566,976 | 480,060,334 | 1.66886 × 10^16 |

C50 used **33.735% fewer NCCL operand bytes** than D50 at these equal 50-update,
equal-data endpoints. Its estimated training compute was 81.316% of D50's.
Each worker held 49,800,448 parameters (two of three Transformer blocks plus
shared input/output components). These are observed endpoint trade-offs, not
an equal-quality savings result. R stopped much earlier and must not be ranked
against D/C by its final loss or total bytes.

NCCL operand bytes are submitted tensor volume, **not physical PCIe/network
traffic**. Socket application traffic is separately counted; about 479.85 MB
per D/C run came from the two full-union evaluation snapshots and their protocol.
Snapshot tensor staging was 479,240,192 bytes in each host-device direction per
run. Initialization broadcasts/process bootstrap and final shutdown are outside
the stated communication scope; NCCL-internal staging is not measured by the
explicit snapshot counters. Do not add these different counters and label the
sum physical bandwidth. Raw values are in [summary.json](summary.json) and the
individual reports.

## Data and limits of the comparison

Preparation took 74.168 seconds on `vastai`. The pinned English C4 training
selection contains 125,165,564 SentencePiece IDs from 512 MiB of selected text;
the monitor cache contains 244,991 IDs from 1 MiB. The packed cache occupies about
240 MB. Preparation recorded the final partial document in each selection.
The actual monitor evaluation used **16,384 target tokens**. The 50-update runs
did not cycle through the entire selected training cache.

All runs use 1,024-token contexts and 512 sequences per worker, accumulated from
microbatches of two. The user approved two workers and the public tokenizer/
repository Transformer implementation choices. This is not an exact paper
reproduction. See [the protocol](../../PRELIMINARY.md) for the paper correspondence
and [preparation.json](preparation.json) for the immutable data identity.

These observations cover one seed, one outer update, a small monitor prefix,
and only the first 50 of 1,000 warmup updates. There is no frozen Q, final
held-out quality test, full-C4 run, multi-seed screen, or measured physical-link
bandwidth result. The central hypothesis remains unanswered. The next stages
are specified in [SCALING_PLAN.md](../../SCALING_PLAN.md); longer execution awaits
the requested next-stage runtime budget.

## Validation and retained evidence

The initial server suite ran 56 tests in 377.323 seconds: 53 passed, two required
four GPUs and were skipped, and one failure-injection fixture timed out during
process startup. The fixture was corrected to allow normal startup before
applying its two-second failure-detection timeout. The affected test plus all
configuration/static checks then passed (13 tests, 2.531 seconds). No full-suite
rerun was needed after that fixture-only correction: 54 unique tests passed
across the suite and targeted follow-up. Both logs and the scope are retained in
[validation.json](validation.json), [tests.initial.txt](tests.initial.txt), and
[tests.final.txt](tests.final.txt).

Numerical checks included original model preservation, uneven microbatch
accumulation, DDP versus manual averaging, exact DDP restart, existing all-family
checkpoint continuation, and BF16/FlashAttention R/D/C execution. The artifact
verifier checked all six checkpoint files, source/config consistency, matching
data/model/optimizer settings, identical initial full-model evaluations, token
counts, and exact expected collective operand counts. See
[verification.json](verification.json). It loads no model or checkpoint tensors:

```sh
python -m osp_gpu.scripts.verify_preliminary --root /workspace/osp-runs --output /workspace/osp-verification.json --source-revision fb20430ab5b8e04bbd1868f3c33bfd872157f4d6
```

Raw run records: [R](r/report.json), [D50](d50/report.json),
[C50](c50/report.json). Each directory also contains the consumed ledger, exact
run configuration, round summaries, and the complete checkpoint manifest.
The checkpoint tensors remain at `/workspace/osp-runs/{r,d50,c50}/checkpoint-*`.
The cache remains at `/workspace/osp-data/c4-sp32000-preliminary`.

This instance's workspace is not a persistent host volume. Stop/start preserves
the container, but recycling or destroying it removes these server-only files.
The user controls the rental lifecycle and billing. Reproduce the environment
from [environment.txt](environment.txt) or
[requirements.blackwell.lock](../../requirements.blackwell.lock), and use
[scripts/preliminary.sh](../../scripts/preliminary.sh) for fresh bounded runs.
The recorded output directories are already consumed and cannot be silently
reused; preserve them and choose a separate explicitly scoped comparison.

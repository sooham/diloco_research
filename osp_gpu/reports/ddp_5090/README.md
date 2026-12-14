# C4 DDP on two RTX 5090s

On 2026-12-14 UTC we measured two 32,607 MiB RTX 5090s at 450 W each.
The [launch instructions](../../DDP_PERFORMANCE.md) reproduce the eight-step
profiles. [Trial records](summary.json) include per-step times, sampled
and allocated memory, checkpoint state hashes and report SHA-256s.

| Model | Previous training targets/s | Selected mean targets/s | Previous monitor | Selected mean monitor | Peak GPU 0 / 1 MiB |
|---|---:|---:|---:|---:|---:|
| 60M | 841,343 | 845,452 (+0.5%) | 1.893 s | 0.403 s (4.69×) | 18,283 / 17,780 |
| 150M | 246,329 | 304,826 (+23.7%) | 5.816 s | 1.106 s (5.26×) | 26,535 / 26,032 |

The previous settings are one run each of the original `make ddp` presets
at `81bb8ed`. The new figures average the selected trial and its automatic
Makefile repeat. Each rate divides the targets in updates 3–8 by their total
wall time. Monitor times cover the final evaluation including assembly.
Compilation, initial evaluation, startup, and saving the checkpoint contribute
to supervised time. Compiler caches were reused. The 60M training difference
is small enough to be sensitive to run variation. The clear gain there is
in evaluation. These short measurements cannot predict convergence,
full-cache I/O or total time for a long run.

## Training sweep

All rows except the original 150M plan use compiled Transformer features
and fused linear cross-entropy. The original 150M plan uses eager PyTorch.
Each step predicts 1,048,576 tokens. Neither the learning rate nor the
effective batch changed. GPU peaks are 250 ms samples and may miss spikes.

| Model | Microbatch | Monitor path and batch | Targets/s | Larger GPU peak MiB | Supervised s |
|---|---:|---|---:|---:|---:|
| 60M | 64 | Original 4 | 841,343 | 11,505 | 56.97 |
| 60M | 128 | Original 4 | 844,929 | 19,211 | 35.45 |
| 60M | 32 | Replicas 8 | 818,481 | 7,929 | 24.65 |
| 60M | 64 | Replicas 8 | 834,110 | 11,457 | 24.20 |
| 60M | 128 | Replicas 8 | 847,102 | 18,283 | 24.77 |
| 60M | 192 | Replicas 8 | 847,131 | 26,997 | 30.14 |
| 60M | 128 | Makefile repeat | 843,801 | 18,283 | 24.22 |
| 150M | 8 | Original 1 | 246,329 | 12,741 | 63.02 |
| 150M | 32 | Original 4 | 300,136 | 20,263 | 61.97 |
| 150M | 16 | Replicas 8 | 290,572 | 12,683 | 53.89 |
| 150M | 32 | Replicas 8 | 300,264 | 20,095 | 48.30 |
| 150M | 48 | Replicas 8 | 304,489 | 26,535 | 56.61 |
| 150M | 48 | Makefile repeat | 305,162 | 26,535 | 51.86 |

For 60M, 192 gained only 29 targets/s over 128 while using 8,714 MiB more
on GPU 0. For 150M, 48 was the fastest tested and left 6,072 MiB of sampled
headroom. The smaller 32 setting is a useful fallback. Its speed shows that
most of the 150M gain over eager came before increasing from 32 to 48.
We did not test 64 on 150M because the measured allocation slope left
little room for allocator overhead.

## Monitor and correctness

Each model was timed on one GPU for 512 consecutive monitor sequences
at initialization. Four timed passes per setting followed warmups, with
batch sizes visited in ascending and descending order. Values are medians
in seconds. The DDP jobs above timed both ranks together on all 1,024 sequences.

| Model | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---:|---:|---:|---:|---:|---:|
| 60M | 0.4256 | **0.4048** | 0.4200 | 0.4275 | 0.4251 | 0.4232 |
| 150M | 1.1731 | **1.0938** | 1.1491 | 1.1713 | 1.1584 | 1.1507 |

On the same step-8 weights, we rescored all monitor tokens with three
loss implementations using BF16 logits. The FP32 check casts those logits
before PyTorch cross-entropy. The fused reduction agreed with that check
within 0.0000001 nats/token. The old autocast loss rounded differently.

| Model and microbatch | Autocast loss | Fused loss | FP32 loss check |
|---|---:|---:|---:|
| 60M, 128 | 10.36770543 | 10.36771086 | 10.36771092 |
| 150M, 32 | 10.14460239 | 10.14486382 | 10.14486387 |

Every job had identical parameters and AdamW state on both ranks.
The checkpoint state hash matched across monitor paths at fixed training
settings (60M at 64 and 128, 150M at 32). Both selected presets reproduced
their own checkpoint state hash and final monitor loss exactly. Use
`make ddp-matched` for matched cross-method studies.

## Scope and accounting

All training jobs used the Blackwell lock in `/workspace/osp-env`, Python
3.12.16, PyTorch 2.9.1+cu128 and Triton 3.5.1. The seed-7 profile used
the first 128 MiB training budget and the 8 MiB monitor budget of the
English C4 screening design. It prepared no tune or holdout split.
Thirteen independent eight-step jobs reused the sample across trials,
processing 109,051,904 training targets and about 7.58 × 10¹⁶ estimated
training FLOPs in 556.03 supervised seconds. This excludes preparation,
isolated evaluation checks and tests. The original 1,000-step warmup and
88,000-step learning rate schedule stayed in the plans. All jobs stopped
at step 8.

Per job, NCCL collective operand totals remained 3,833,921,664 bytes for
60M and 9,654,157,440 for 150M. Running the monitor on existing replicas
removed the two model snapshots (479,240,192 and 1,206,769,664 bytes of
socket payload, respectively). Control messages remain. These counters
do not measure physical link bytes or communication to a quality target.

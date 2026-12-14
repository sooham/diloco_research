# DDP performance on two RTX 5070s

Measured on 2026-12-14 UTC with the existing 60M English C4 screening cache,
seed 7, PyTorch 2.9.1+cu128, BF16 FlashAttention, FP32 parameters and AdamW
state, and a 200 W limit on each 12,227 MiB card. Use the
[DDP commands](../../DDP_PERFORMANCE.md) to run the selected preset.
[Machine-readable measurements](summary.json) include step times, source
digests, report hashes, checkpoint fingerprints and GPU profile summaries.

**The selected setting is compiled training with 32 sequences per microbatch
and 4 per evaluation batch.** The final Makefile trial processed 268,260
training targets/s versus 206,136 for the fresh matched DDP baseline.
That is a 30.1% throughput increase and a 23.2% reduction in training time
per update. The eight-step jobs took 56.73 and 62.68 supervised seconds,
respectively. The short jobs include startup, two evaluations, saving and
shutdown. The final run benefited from the compiler cache.

## Eight-update trials

Each update used 512 sequences per GPU, two GPUs, and 1,024 targets per
sequence. Each successful trial therefore consumed 8,388,608 training
targets and an estimated 3.284 × 10¹⁵ training FLOPs. All runs used the
same initialization, sampling order, learning-rate schedule, optimizer and
monitor prefix. The training rate divides the targets in steps 3–8 by
their total round time. First-use compilation and setup remain in the
supervised totals. Training rates exclude evaluation and checkpoint time.
The peak columns are the highest device-wide readings from 250 ms
`nvidia-smi` sampling, in MiB. The evaluator shares GPU 0.

| Trial | Compile | Microbatch | Eval batch | Targets/s | Final eval (s) | GPU 0 / 1 peak | Supervised (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| mb8 | off | 8 | 1 | 206,136 | 5.67 | 8,063 / 7,134 | 62.68 |
| mb12 | off | 12 | 1 | 208,062 | 5.21 | 9,529 / 8,600 | 61.61 |
| mb16 | off | 16 | 1 | failed | out of memory | 11,797 / 11,016 | 55.21 |
| compile8 | on | 8 | 1 | 256,026 | 5.65 | 4,645 / 3,716 | 73.45 |
| compile16 | on | 16 | 1 | 261,477 | 5.22 | 5,949 / 5,020 | 65.90 |
| compile32 | on | 32 | 1 | 268,328 | 5.21 | 9,651 / 8,722 | 67.05 |
| eval4 | on | 32 | 4 | 268,450 | 4.41 | 10,493 / 8,722 | 57.25 |
| eval8 | on | 32 | 8 | 268,125 | 4.61 | 8,995 / 8,722 | 57.62 |
| make_bench | on | 32 | 4 | 268,260 | 4.39 | 8,995 / 8,722 | 56.73 |

The uncompiled 16-sequence trial finished eight updates but GPU 0 ran out of
memory during the last evaluation, even with an evaluation batch of one.
There is no complete endpoint for that trial. No retry was made.

The first compiled trial took 20.52 s for step 1 and averaged 4.10 s over
steps 3–8. At the same microbatch of 8, the eager average was 5.09 s.
Increasing the compiled microbatch to 32 brought it down to 3.91 s.
The final Makefile run took 7.79 s on the first step. Compiler caches and
the number of input shapes affect startup.

All monitor observations evaluated 1,048,576 targets. At microbatch 32,
the final forward and loss pass took 4.14 s at evaluation batch 1, 3.34 s at
4, and 3.33 s at 8, excluding snapshot assembly. The 0.01 s difference
does not justify doubling the evaluation batch. The last two trials
released the training process's unused CUDA cache on GPU 0 at evaluation
boundaries. The earlier eval4 trial retained that cache. These differences
and the single short trials limit comparisons of small timing gaps.

## Verification and interpretation

- Step-8 monitor loss was 10.3677484 nats/token for the baseline and
  10.3677548 for the selected setting. The step-8 full training-state
  fingerprint was identical across compiled microbatch-32 trials with
  evaluation batches 1, 4 and 8. Checks of both workers' saved weights and
  Adam moments matched exactly for the baseline, compile32, eval4 and eval8.
- The two-GPU compiled fixture checked early loss against eager execution,
  exact equality between ranks, and an identical state hash for the next
  update after checkpoint restoration.
- Each completed eight-step trial counted 3,833,921,664 NCCL operand bytes.
  These counts do not measure physical link traffic. The training algorithm
  and communication frequency remain unchanged.
- At the two measured rates, 88,000 steps would take about 5.18 and 3.98
  days of training rounds. This extrapolation excludes preparation, full
  cache I/O differences, evaluations, saving, startup, and interruptions.
  No full-C4 training, holdout evaluation or long-run quality study took
  place. All eight steps fall within learning-rate warmup.

## Kernel traces and optimizer choice

Two separate three-update Nsight Systems captures used the final runtime
with evaluation batch 1 for both. We counted CUDA kernels on GPU 1, which
does not host the evaluator. The captures include startup and have tracing
overhead. They are excluded from the throughput table.

| GPU 1 measurement | Eager, microbatch 8 | Compiled, microbatch 32 |
|---|---:|---:|
| Kernel launches | 90,062 | 21,687 |
| Summed kernel time | 15.42 s | 12.43 s |
| Vectorized elementwise kernels | 58,244 | 12,091 |
| Summed vectorized elementwise time | 2.62 s | 0.26 s |

The traces show fewer launches and less elementwise work with the combined
changes. Kernel times can overlap. The traces alone cannot separate batching
from compilation. The equal-microbatch training trials above isolate the
throughput gain from compilation.

AdamW remains unchanged. [PyTorch's fused AdamW](https://docs.pytorch.org/docs/2.9/generated/torch.optim.AdamW.html)
combines multiple optimizer operations across tensors into fewer GPU kernels.
This run executes AdamW once per 16 forward/backward passes. The entire
post-backward phase, including clipping, optimizer work, finite checks and
coordination, averaged 24 ms of a 3.91 s step. Fusion can only accelerate
part of that phase. A future trial would need to account for the current
CPU step-counter checks and validate optimizer state and exact restart.

## Evidence locations

The host directory `/workspace/osp-ddp-profile-20261214-0553` retains the
original configurations, logs, telemetry, ledgers, checkpoints, source
checksums and both Nsight reports. Its `code` directory contains the first
compiled worker. The `release` directory contains the deployed worker with
cache release. The original GPU checkout kept its existing Python sources.
The final Makefile trial is stored separately in the timestamped directory
listed in `summary.json`. To regenerate the summary on that host, run
`/workspace/osp-env/bin/python summarize.py` from the host evidence directory.
The eleven supervised jobs including the failed trial and two traced jobs
used 637.8 seconds in total. The separate correctness test took 29.0 seconds.
Those totals exclude setup, log processing, and rental idle time.

# DDP linear cross-entropy on two RTX 5070s

Measured 2026-12-14 UTC on the prepared English C4 screening cache, with
59,905,024 parameters, seed 7, BF16 FlashAttention, FP32 AdamW, PyTorch
2.9.1+cu128 and Triton 3.5.1. Both 12,227 MiB cards had 200 W limits.
The [DDP commands](../../DDP_PERFORMANCE.md) select the fastest measured
steady training configuration. [Raw timing and trace summaries](summary.json)
include individual steps, checkpoint fingerprints and report hashes.

## End-to-end benchmarks

Each job used eight updates of 1,048,576 training targets and evaluated
the same 1,048,576 monitor targets at steps 0 and 8. Training rate uses the
total wall time of updates 3 through 8. Supervised time includes startup,
compilation, evaluation and the final checkpoint. Allocator peaks are per
worker. Device peaks are the largest 250 ms samples across all processes on
each GPU and may miss brief spikes. GPU 0 also hosts the evaluator.

| Setting | Microbatch | Eval batch | Tokens/s | Worker peak MiB | GPU 0 / 1 MiB | Supervised s |
|---|---:|---:|---:|---:|---:|---:|
| Original matched | 8 | 1 | 206,274 | 5,157 | 8,063 / 7,134 | 62.00 |
| Previous compiled | 32 | 4 | 268,264 | 6,739 | 8,995 / 8,722 | 57.35 |
| Fused, compiled features | 32 | 4 | 269,352 | 5,911 | 7,161 / 6,888 | 61.15 |
| Fused, compiled features | 64 | 4 | 270,627 | 9,376 | 10,617 / 10,344 | 63.93 |
| Default repeat via Makefile | 64 | 4 | 270,053 | 9,376 | 10,617 / 10,344 | 56.91 |
| Previous compiled repeat via Makefile | 32 | 4 | 268,399 | 6,739 | 8,995 / 8,722 | 57.33 |

The two fused-64 rates averaged 270,340 tokens/s, 0.75% above the
compiled-32 mean of 268,331 and 31.1% above the original eager measurement.
The advantage over the previous compiled setting was small in both orders
(0.88% and 0.62%). The much larger change from eager includes compilation
and batching. Fused-64 and compiled-32 produced step-8 monitor losses of
10.367746 and 10.367755 nats/token, respectively. Each setting repeated
its own exact checkpoint state hash. The weights and Adam state agreed
exactly between ranks for all six eight-step jobs.

At fixed microbatch 32 the fused path saved 829 MiB of peak allocation
per worker and gained 0.4% throughput. Increasing to 64 consumed more
memory and left about 1,610 MiB on GPU 0 at its sampled peak. The first
fused-64 step took 13.87 seconds versus 8.00 for the prior compiled
setting. Warm throughput matters for the 88,000-step plan. Short jobs
can lose that benefit to compilation. These screens only measure warmup
steps and do not establish long-run quality or full-cache performance.

## Output layer and GPU traces

On a single GPU, synthetic 32,768 × 896 hidden states and a 32,000-word
head were timed with CUDA events, using six forward/backward samples
after warmup. Apple's [Cut Cross-Entropy](https://github.com/apple/ml-cross-entropy/tree/3de376c106a1916bc5e1b619f9c77c87a461ee1c)
in exact mode took 212.28 ms versus 97.29 ms for the compiled reference.
It reduced incremental peak allocation to 333 MiB, but repeated gradients
differed bitwise. It is neither required nor enabled by the DDP launcher.

The local implementation projects token chunks, then fuses loss and score
gradient calculation in place. A sweep covered 4,096, 8,192 and 16,384
tokens and several warp counts. The chosen 16,384-token, eight-warp
kernel took 95.95 ms including matrix operations versus 97.39 ms in the
paired reference. Incremental peak allocation was 1,277 versus 2,165 MiB.
Repeated outputs and gradients were identical. Relative L2 differences
from compiled PyTorch were 0.0014% for hidden gradients and 0.166% for
weight gradients. The weight gradient accumulates in FP32 across chunks.

Separate three-update Nsight Systems traces compared compiled-32 with
fused-64 on GPU 1, without the evaluator. Total kernel launches fell from
21,687 to 15,533. Between the first and last norm reductions, the reference
ran 128 kernels with softmax in their names (342 ms). The fused version
ran 64 loss/gradient kernels (254 ms). Matrix kernels still dominate.
This comparison includes a batching change. Kernel sums can overlap and
include waits. The traces were excluded from the throughput comparison.

## Checks and provenance

Each eight-step job counted 3,833,921,664 NCCL operand bytes, with about
480 MB of separate socket traffic per job. These counters do not measure
wire bytes. The six timing jobs and two traces together consumed 56,623,104
training targets, 2.217 × 10¹⁶ estimated training FLOPs and 470.39 supervised
seconds, excluding setup, isolated head probes, correctness tests and idle time.

The CUDA tests exercise tied input and output gradients with a partial
last tile, both FP32 reduction and eager autocast references, matching
rank state and exact checkpoint continuation. The first test exposed a
0.000118 difference from eager BF16 rounding on a synthetic vocabulary
of 1,000. With identical scores and FP32 reductions, maximum absolute
per-token error was below 0.000001. The tests retain a strict 0.00002
FP32 loss tolerance and separately check eager loss within 0.002 and both
gradient comparisons within 0.5% relative L2.

The server evidence directory is `/workspace/osp-ddp-ce-20261214-0618`.
It contains the local baseline commit `13d83fc` under `ref`, the fused
runtime `5ac893b` under `fused`, and the Makefile release `ebb9907` under
`release`. The previous optimized checkout matched the baseline runtime
checksums. All Python runtime files used in the fused trials match the
release. Each run retains its own ledger, GPU samples for timing runs,
report and checkpoint. The two Nsight captures are in `trace32` and
`trace64`. Run `report.py` and `check_states.py` in that directory with
the server Python to inspect the evidence.

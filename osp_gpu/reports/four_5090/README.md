# Four RTX 5090s · C4 screening · December 14, 2026

Profiling stopped for a host change. Both stock eight-step DDP baselines completed.
The compiled 400M run paused cleanly at step 5. The compiled 150M four-rank run
never started. No production preset or model changes were kept.

## Measurements

| Model | Stock DDP tokens/s, steps 3–8 | Stock single-GPU forward + backward | Compiled + fused single-GPU forward + backward |
|---|---:|---:|---:|
| 150M | 333,856 | 90.67 ms | 69.08 ms |
| 400M | 160,486 | 200.21 ms | 163.38 ms |

For the 400M four-GPU comparison, the common steps 3–5 averaged **160,848**
stock and **191,480** compiled tokens/s (+19.0%). This is a partial timing
comparison with no final compiled monitor evaluation. The first compiled update
took 33.79 s versus 13.40 s stock. Startup costs matter for short runs.

The DDP rate divides total target tokens by total round wall time in the stated
window. It includes gradient synchronization and AdamW. Monitoring, checkpointing,
startup and shutdown are outside those windows. Each update used 512 sequences
per GPU, 1,024 tokens per sequence and microbatch 8. Both paths used seed 7,
BF16 FlashAttention, FP32 training state and the same pinned C4 training and
monitor prefixes. No holdout was used. See the [recipe](evidence/recipe.json)
and [environment](evidence/versions.txt).

Single-GPU measurements used a fixed 8,192-token microbatch and the median of
nine CUDA event timings after three warmups. The 150M and 400M probes ran on
GPUs 0 and 1 respectively. The comparison used the existing compiled Transformer
and fused linear cross-entropy. Relative gradient L2 differences from stock
were 0.44% and 0.74%. Use the CUDA event timings in the [150M](evidence/initial-150M.json)
and [400M](evidence/initial-400M.json) records. Profiler event totals include
overlapping compiled graph annotations. The original profiling scripts are
preserved in commit `c39a65e`. The revised profiler excludes those annotations
from future event totals. The saved reports and CUDA event timings are unchanged.
These checks establish neither training quality nor performance on different hardware.

## Interconnect

The [topology](evidence/topology.txt) showed Gen5 x16 on GPUs 0–1 and Gen5 x8 on
2–3 under load. CUDA peer access was unavailable on all pairs. [NCCL channels](evidence/transports.txt)
used shared host memory. The [link probe](evidence/links.json) measured 256 MiB
all-reduce algorithm bandwidth of 26.74 GB/s on 0–1, 15.98 GB/s on 2–3, and
11.74 GB/s across all four. Only this diagnostic used CPU affinity local to the
GPUs. No host binding or forced NCCL transport is in the retained scripts.

## Handoff

The source revision is [recorded here](evidence/revision.txt). The evidence
contains reports, per-round timings, GPU telemetry, ledgers and checkpoint
manifests. Checkpoint tensors and tokenized C4 are remote-only. The partial
benchmark used its one permitted session. Start a fresh pair on a new host
and measure the actual topology before comparing methods.

The reusable modules are `osp_gpu.scripts.profile_four` (prepare, preview or
bench), `osp_gpu.scripts.profile_kernels` (single-device probe), and
`osp_gpu.scripts.profile_links` (four-rank NCCL test). Use their `--help`
for options. Both timing variants use the same model specification.

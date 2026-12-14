# Four RTX 5090s on PCIe Gen4 ×16 · C4 screening · December 14, 2026

For sustained training at similar hourly rates, keep this host. Stock DDP
processed 13.3% more targets/s for 150M and 11.3% more for 400M than the
[previous host](../four_5090/README.md) after warmup. The two stock comparisons
matched on training sources, data hash and settings. The earlier host had
faster collective communication. A workload that synchronizes more often
could rank the hosts differently. We have no C50 measurement from the old host.

## What changed

The four-worker presets use the existing compiled Transformer and Triton
linear cross-entropy. The new state check reduces each CUDA FP32 tensor to
its minimum and maximum before checking finiteness. A NaN propagates to
the extrema and either infinity survives. CPU Adam counters are checked
together. This saves multiple memory passes per tensor and keeps temporary
DiLoCo deltas bounded to one tensor at a time. The check runs after every
inner update in C50.

The preset keeps microbatch 8 except for 400M DDP, which uses 16. The
compiled single-GPU probe took 274.53 ms for 16 sequences compared with
286.00 ms for two groups of eight on a different card. The larger
microbatch costs memory. Use `DDP_MICROBATCH=8` for more headroom.
The four-worker C50 preset also uses the existing whole-tensor holder
reductions. No transport, CPU affinity or host-specific workaround is set.

The architecture and training semantics stayed fixed in each pair. Both
sizes use 12 Transformer blocks, RoPE, RMSNorm, bias-free SwiGLU, global
depth initialization and tied input/output weights. The exact unique counts
are 151,181,184 and 388,929,024. Both runs in each pair use BF16
FlashAttention, FP32 AdamW state, seed 7, the same LR schedule, fixed block
assignment, the same effective batch and identical data order. Compiled
arithmetic and microbatch grouping can change rounding.

## Kernel measurements

| Model | Stock | Fused loss only | Compiled + fused | CUDA events, stock → compiled | Relative gradient L2 error vs stock |
|---|---:|---:|---:|---:|---:|
| [150M](evidence/probe-150M-mb8.json) | 82.20 ms | 77.54 ms | 63.35 ms | 1,924 → 657 | 0.44% |
| [400M](evidence/probe-400M-mb8.json) | 174.74 ms | 170.19 ms | 143.00 ms | 1,912 → 645 | 0.74% |

Each time is the median of nine CUDA event timings after three warmups
on a fixed 8,192-token forward/backward pass. One process per card
ran concurrently, with 150M and 400M on GPUs 0 and 1 and the separate
microbatch 16 probes for [150M](evidence/probe-150M-mb16.json) and
[400M](evidence/probe-400M-mb16.json) on GPUs 2 and 3. The event counts
are from a separate profiler pass.
Matrix multiplies in the top 20 kernels account for 73% and 76% of the
compiled GPU time. Most of the observed reduction comes from compiling
the Transformer in addition to fusing its output loss.

The [state check](profile_state.py) independently timed full-sized parameter
and AdamW tensors on GPU 0, including the host read. In 20 alternating
pairs after four warmup pairs, median times fell from 17.74 to 4.44 ms
and 18.94 to 4.45 ms. See [samples](evidence/state.json) and
[CUDA checks](evidence/validation.txt) for nonfinite inputs, tied gradients
and uneven loss tiles.

## Four-GPU training

| Method | Model | Stock → tuned targets/s | Gain | Peak GiB, stock → tuned | Final monitor loss, stock → tuned | Supervised seconds, stock → tuned |
|---|---|---:|---:|---:|---:|---:|
| DDP | 150M | [378,286](evidence/stock-150M/benchmark.json) → [480,685](evidence/compiled-150M/benchmark.json) | +27.1% | 10.24 → 7.35 | 10.050341 → 10.050127 | 78.93 → 76.66 |
| DDP | 400M | [178,646](evidence/stock-400M/benchmark.json) → [222,168](evidence/compiled-400M/benchmark.json) | +24.4% | 17.73 → 21.28 | 9.846773 → 9.846568 | 146.23 → 125.94 |
| DiLoCo + SDP (C50) | 150M | [525,669](evidence/stock-C50-150M/benchmark.json) → [750,804](evidence/compiled-C50-150M/benchmark.json) | +42.8% | 7.27 → 4.73 | 6.610514 → 6.610708 | 45.13 → 52.93 |
| DiLoCo + SDP (C50) | 400M | [283,681](evidence/stock-C50-400M/benchmark.json) → [350,739](evidence/compiled-C50-400M/benchmark.json) | +23.6% | 11.73 → 9.15 | 6.405580 → 6.405710 | 77.30 → 84.72 |

Both C50 jobs took longer end to end with compilation despite the higher
warm rates. Use stock for a C50 job this short. The tuned
path is a better candidate for longer runs. Each optimized C50 loss was
slightly higher and each optimized DDP loss slightly lower. All absolute
changes were below 0.00022 nats per token.

Each rate divides all ranks' timed targets by the sum of round wall times,
including gradient accumulation, clipping, synchronization and AdamW.
DDP timed steps 3–8 of eight with 512 sequences per worker. C50 timed
intervals 2–4 of four with 16 sequences per worker and 50 updates between
synchronizations. Each worker owns six blocks and each block has two
holders. The reduced C50 batch gives multiple intervals on the small
cache, so compare within each row only. The production preset leaves
a 512-sequence plan at 512. It was previewed at that size, while the
four-worker C50 timings here used 16.

Peak memory is the largest per-worker PyTorch allocation in GiB.
Supervised time covers worker start and stop, initial and final monitoring,
compilation, training and checkpointing. Short jobs can take longer with
compilation. The first 150M DDP update took 25.61 s tuned versus 6.14 s
stock. The 400M stock run had an unusually slow 28.80 s first step.
Compiler caches were shared across the probes and training runs.
This is one trial per setting, with stock run first. Host load including
a separate CPU C4 download, compiler cache state and storage can affect
elapsed times. A connection timeout between jobs delayed the queue.
All eight ledgers belong to separate, completed single sessions.

## Data and accounting

The screening prefix used 128 MiB of English C4 training text and 8 MiB
of monitor text. The [receipt](evidence/stock-150M/data-verification.json)
records 31,268,485 train and 1,958,099 monitor tokens. Each run monitored
131,072 targets twice and used no holdout. The short loss comparisons check
for obvious regressions. They cannot establish convergence or communication
savings at equivalent quality.

| Method and model | Training targets | Estimated training PFLOP | Training NCCL operand bytes | Monitor NCCL operand bytes |
|---|---:|---:|---:|---:|
| DDP 150M | 16,777,216 | 17.75 | 19,351,191,808 | 0 |
| DDP 400M | 16,777,216 | 42.95 | 49,782,915,328 | 0 |
| C50 150M | 13,107,200 | 8.06 | 5,755,330,560 | 3,920,265,216 |
| C50 400M | 13,107,200 | 18.71 | 14,018,641,920 | 10,872,815,616 |

These quantities agree before and after. The FLOP estimate uses the
project's dense attention convention. NCCL counts sum submitted tensor
sizes over ranks. Each interval contributes four bytes per owned
parameter plus an eight-byte scalar per DDP worker. C50 broadcasts
missing blocks to assemble the full monitor model. The number of calls
can change with bucketing and chunking. Socket control traffic is
recorded separately in each report. Physical wire bytes are unknown.

All GPUs ran at [PCIe Gen4 ×16](evidence/loaded.csv) with
[no CUDA peer access](evidence/links.json). NCCL used
[host shared memory](evidence/transports.txt). Four-rank all-reduce
algorithm bandwidth for 256 MiB was 3.68 GB/s versus 11.74 GB/s on the
old host. This is logical tensor size divided by median slowest-rank time.
No NVLink measurements were made.

## Reproduction

Run `python3 osp_gpu/reports/four_5090_pcie/verify.py` from the repository
root to check the saved results offline. [Evidence](evidence/) includes
the configuration, source hashes, ledgers, round timings, memory samples
and checkpoint manifests. Model tensors and the data cache remain remote.

The baseline runtime was `6073641`. Tuned runtime `5773af4` changes only
`state.py` among the top-level training modules. Use the profiling script
from `5773af4` for both sides, restoring `state.py` from `6073641` in
a separate baseline copy for the original checks. The stock flag alone
selects eager training and keeps whichever state check is installed.
Use the [same packages](evidence/versions.txt) and fresh output directories.
The following example runs one pair of workloads on the tuned side.

```sh
export PATH="/workspace/osp-env/bin:$PATH"
export OMP_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 TORCHINDUCTOR_COMPILE_THREADS=2
D=$(mktemp -d)
python -m osp_gpu.scripts.profile_four prepare --cache "$D/c4"
python -m osp_gpu.scripts.profile_four bench --cache "$D/c4" --scale 400M \
  --variant compiled --microbatch 16 --output "$D/compiled-400M"
python -m osp_gpu.scripts.profile_four bench --cache "$D/c4" --scale 400M \
  --variant compiled --arm C50 --warm-local --microbatch 8 --output "$D/compiled-C50-400M"
```

Use `--scale 150M --microbatch 8` for the other size. Baselines use
`--variant stock --microbatch 8` throughout. For the isolated probes use
`python -m osp_gpu.scripts.profile_kernels --trace --cache "$D/c4" --scale 150M --output "$D/trace.json"`
and `python -m osp_gpu.reports.four_5090_pcie.profile_state` on the tuned copy.

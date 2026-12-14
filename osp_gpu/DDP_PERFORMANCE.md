# Faster DDP for C4

`make ddp`, `make ddp-fast` and `make ddp-bench` select the following
BF16 FlashAttention presets. The batch sizes in the table are **per GPU**.

| GPUs | Model | Train microbatch | Passes per update | Monitor batch | Monitor GPUs |
|---|---|---:|---:|---:|---:|
| 2 × RTX 5090 | 60M | 128 | 4 | 8 | 2 |
| 2 × RTX 5090 | 150M | 48 | 11 | 8 | 2 |
| Original preset, profiled on 2 × RTX 5070 | 60M | 64 | 8 | 4 | 1 |

All three use compiled features and fused linear cross-entropy. Each update
still uses 512 sequences per GPU × 1,024 tokens × 2 GPUs = 1,048,576 targets.
The 150M preset processes ten groups of 48 and one of 32. Losses are weighted
by the number of sequences, and only the final backward pass averages gradients
across ranks. The monitor still scores 1,024 sequences in total.

## Commands

From the repository root on the Linux GPU host, the following commands use
the project venv. The first prepares a small training sample, the monitor
and two eight-step plans. It reuses a matching cache and never launches a job.
The second previews the selected settings without initializing CUDA.

```sh
/workspace/osp-env/bin/python -m osp_gpu.scripts.prepare_ddp_profile
make -s ddp STUDY=profile-60m-seed7 DDP_PREVIEW=1
```

For a bounded speed check using these plans, run
one trial at a time. Each command starts a fresh eight-step training job,
evaluates at steps 0 and 8, saves a checkpoint and uses at most 300 supervised
seconds or the plan's lower time limit.

```sh
make ddp-bench STUDY=profile-60m-seed7
make ddp-bench STUDY=profile-150m-seed7
```

The benchmark prints the output directory. Its `benchmark.json` separates
steady training throughput, first-step time, evaluation, and allocator
peaks. When available, `nvidia-smi` samples every 250 ms into `gpu.csv`.
These samples include other processes on each GPU and can miss short spikes.
Use `DDP_MICROBATCH` and `DDP_EVAL_BATCH` to test one change at a time.
Check the last evaluation and memory margin before selecting a configuration.

For a normal run, choose **one** of the following. The default study is
the 400-step screen. The 88,000-step plan requires the separate
[full C4 cache](FULL_C4.md). A full data selection does not imply one epoch.

```sh
make ddp
make ddp STUDY=full-c4-60m-seed7
```

`make ddp-fast` is an alias of `make ddp`. Use `make ddp-matched` to retain
the original matched plan, study directory and comparison settings. The DDP-specific
launcher reads `r.json` without editing it, validates the overrides, and
records the effective settings in each run's `run.json`. Tuned and benchmark
directories have distinct names under `osp-runs` and `osp-tensorboard`.
Use the original matched runs for cross-method comparisons. Changes in
batching and compiled arithmetic can produce small rounding differences.

The launcher checks for exactly two GeForce RTX 5090s via `nvidia-smi`.
It checks the C4 dimensions (3 or 12 blocks, width 896, 16 heads of width
64 and MLP ratio 4), context, vocabulary, precision, attention backend, worker
count and batch size. The same presets are available for RoPE, RMSNorm and
SwiGLU. The original measurements used learned positions, LayerNorm and GELU.
Recheck memory and throughput on the new architecture.
On other hardware or when detection fails, it uses the original 60M preset
and leaves the 150M plan alone. `DDP_HARDWARE=original` forces that behavior.
`DDP_HARDWARE=5090` explicitly selects the 5090 presets on compatible plans.
`DDP_COMPILE=0` disables the compiled defaults. `DDP_FUSED_CE=0` selects
the compiled PyTorch loss and defaults to microbatch 32. Explicit sizes win.
`DDP_MONITOR=0` restores the separate evaluator for monitoring.

## Training and evaluation

The optimized worker compiles the Transformer through its final normalization.
The DDP objective projects up to 16,384 tokens at once with the tied head.
A Triton kernel computes full-vocabulary cross-entropy in FP32 and reuses
the BF16 score buffer for the score gradient. The worker computes both matrix
gradients immediately and accumulates the weight gradient in FP32 across
chunks. Backward applies the upstream scalar, including the actual fraction
of the effective batch. Targets are already shifted. This path is for
first-order training with dense labels and up to 32,768 vocabulary entries.
It uses the existing Blackwell lock with PyTorch 2.9.1 and Triton 3.5.1.
The optimizer is still the original FP32 AdamW. Fused AdamW would combine
parameter and moment updates in fewer GPU kernels. The fusion measured here
is in the output projection and cross-entropy, and the optimizer stays unchanged.
The optimizer, DDP communication hook, gradient clipping, monitoring, and
checkpoint state stay outside the compiled objective. The training process
sharing the evaluation GPU releases unused allocator buffers before a
snapshot. This gives the separate evaluator space for its model and logits.
Compiler initialization affects the first update, especially with a cold cache.

On the 5090 pair, each released replica reads a disjoint contiguous part of
the original monitor prefix under `no_grad`. The coordinator combines loss sums
and target counts, including uneven splits. With fused CE enabled, the monitor
uses the same FP32 loss kernel and skips gradient writes. Training state is
unchanged. The ordinary evaluator still handles other splits. This optimizes
validation loss evaluation. No autoregressive decoding benchmark was run.

A checkout containing the fused module uses its own sources by default.
`DDP_DIR` can point to an explicit runtime directory.
Resume from the exact source used for that run with the run's own `run.json`
and exact output directory. The full plan permits clean resumes within its
ledger limits. Benchmark and screening plans have one session each.

## Measurements

See the [two RTX 5090 profiles](reports/ddp_5090/README.md),
[5070 fused loss profile](reports/ddp_fused_5070/README.md) and
[earlier compiler and batching profile](reports/ddp_5070/README.md) for the
trials and kernel traces. Short runs establish throughput and early numerical
checks. They do not establish full-corpus quality, a full-run time guarantee,
or a communication advantage.

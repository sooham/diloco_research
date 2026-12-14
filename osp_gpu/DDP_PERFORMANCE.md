# Faster DDP for 60M C4

On the two RTX 5070s, the fastest tested steady training setting uses
**compiled features, fused linear cross-entropy and microbatch 64**.
Evaluation batch size is 4. The preset keeps all 512 sequences per GPU per
optimizer step, 1,024 tokens per sequence and the full 1,024-sequence monitor.
This yields 8 accumulation passes per worker, with DDP averaging gradients
during the final backward pass. The global update still predicts 1,048,576 tokens.

## Commands

From the repository root on the Linux GPU host, preview the actual plan
without touching CUDA or the dataset.

```sh
make -s ddp STUDY=full-c4-60m-seed7 DDP_PREVIEW=1
```

For a bounded speed check using the already prepared screening data, run
one trial at a time. Each command starts a fresh eight-step training job,
evaluates at steps 0 and 8, saves a checkpoint and uses at most 300 supervised
seconds or the plan's lower time limit.

```sh
make ddp-bench
make ddp-bench DDP_FUSED_CE=0
make ddp-bench DDP_MICROBATCH=32
make ddp-bench DDP_COMPILE=0 DDP_FUSED_CE=0
```

The benchmark prints the output directory. Its `benchmark.json` separates
steady training throughput, first-step time, evaluation, and allocator
peaks. When available, `nvidia-smi` samples every 250 ms into `gpu.csv`.
These samples include other processes on each GPU and can miss short spikes.
The commands test the default, the previous compiled preset, fused training
at the same microbatch as that preset, and the original eager plan.
On larger GPUs use `DDP_MICROBATCH` to test one change at a time.
Check the last evaluation and memory margin before selecting a configuration.

For a normal run, choose **one** of the following. The default study is
the 400-step screen. The 88,000-step plan requires the separate
[full C4 cache](FULL_C4.md). A full data selection does not imply one epoch.

```sh
make ddp
make ddp STUDY=full-c4-60m-seed7
```

The equivalent explicit full-plan launch is

```sh
make ddp STUDY=full-c4-60m-seed7 DDP_MICROBATCH=64 DDP_COMPILE=1 DDP_FUSED_CE=1 DDP_EVAL_BATCH=4
```

`make ddp-fast` is an alias of `make ddp`. Use `make ddp-matched` to retain
the original matched plan, study directory and comparison settings. The DDP-specific
launcher reads `r.json` without editing it, validates the overrides, and
records the effective settings in each run's `run.json`. Tuned and benchmark
directories have distinct names under `osp-runs` and `osp-tensorboard`.
Use the original matched runs for cross-method comparisons. Changes in
batching and compiled arithmetic can produce small rounding differences.

The preset applies to the two-worker 59,905,024-parameter BF16 FlashAttention
C4 recipe with 512 sequences per worker. Other configurations retain plan
settings unless explicitly overridden. `DDP_FUSED_CE=0` selects the earlier
compiled microbatch-32 preset. `DDP_MICROBATCH=32` keeps fusion and allows
more VRAM headroom. Explicit input sizes always take precedence.

The optimized worker compiles the Transformer through its final normalization.
The DDP objective projects up to 16,384 tokens at once with the tied head.
A Triton kernel computes full-vocabulary cross-entropy in FP32 and reuses
the BF16 score buffer for the score gradient. The worker computes both matrix
gradients immediately and accumulates the weight gradient in FP32 across
chunks. Backward applies the upstream scalar, including the actual fraction
of the effective batch. Targets are already shifted. This path is for
first-order training with dense labels and up to 32,768 vocabulary entries.
It uses the existing Blackwell lock with PyTorch 2.9.1 and Triton 3.5.1.
The monitor and final evaluator retain ordinary model logits and PyTorch loss.
The optimizer, DDP communication hook, gradient clipping, monitoring, and
checkpoint state stay outside the compiled objective. The training process
sharing the evaluation GPU releases unused allocator buffers before a
snapshot. This gives the separate evaluator space for its model and logits.
Compiler initialization affects the first update, especially with a cold cache.

On the profiled host, the original checkout keeps the earlier Python sources.
The Makefile finds the optimized package under `/workspace/osp-ddp-ce` when the
local fused module is absent. The previous `/workspace/osp-ddp` is preserved.
A checkout containing the new module uses its own
sources by default. `DDP_DIR` can point to an explicit runtime directory.
Resume from the exact source used for that run with the run's own `run.json`
and exact output directory. The full plan permits clean resumes within its
ledger limits. Benchmark and screening plans have one session each.

## Measurements

See the [fused loss profile](reports/ddp_fused_5070/README.md) and
[earlier compiler and batching profile](reports/ddp_5070/README.md) for the
trials and kernel traces. Short runs establish throughput and early numerical
checks. They do not establish full-corpus quality, a full-run time guarantee,
or a communication advantage.

# Verify execution without a research training run

The user's current scope is **verification only**. Do not launch the proposed
400-update comparison or full-C4 training. The completed short C4 checks are
recorded in [reports/preliminary_c4](reports/preliminary_c4/README.md).

Run checks on the Linux GPU server, never on the Mac. From the repository root,
using the Blackwell environment in [PRELIMINARY.md](PRELIMINARY.md):

```sh
CUBLAS_WORKSPACE_CONFIG=:4096:8 OSP_RUN_MODEL_TESTS=1 OSP_RUN_CUDA_TESTS=1 \
  /workspace/osp-env/bin/python -m unittest \
  osp_gpu.tests.test_final_evaluation \
  osp_gpu.tests.test_pilot \
  osp_gpu.tests.test_synchronization \
  osp_gpu.tests.test_transport \
  osp_gpu.tests.test_sharded_data \
  osp_gpu.tests.test_comparison.Comparison \
  osp_gpu.tests.test_config \
  osp_gpu.tests.test_static -v
```

These checks use tiny synthetic/local text fixtures, temporary checkpoints, and
mocked tokenizer downloads. They do not fetch C4 or execute the paper-sized
training configurations. The model fixtures perform a few optimizer updates to
verify the numerical paths; they are not convergence experiments.

The checks cover:

- Native two-GPU DDP versus manual gradient averaging and exact DDP restart.
- BF16/FlashAttention execution for R, O, D2, C2 and A2, including the preliminary
  combined arm's explicit block assignment for subnetwork methods.
- Explicit scalar read counts across microbatch sizes, nonfinite loss and
  gradient rejection, NCCL stream ordering with a mock collective, and
  rejection of missing participants and mismatched release steps. These unit checks do
  not measure CUDA timing or implicit synchronization inside kernels.
- Accumulation versus a full batch, including an uneven final microbatch.
- Flat/sharded data equivalence, SentencePiece packing, interruption/resume,
  changed-file detection, cross-shard contexts, and bounded open mappings.
- Shared configuration/data/model settings across R/D50/O/C50, matched SDP
  assignments, and rejection of plans that would unexpectedly reuse training data.
- Full-union checkpoint evaluation without changing training state, with one
  bounded holdout attempt and rejection of changed/incomplete selections.

`python -m osp_gpu validate --config ...` separately validates a complete run
specification without constructing a model or touching CUDA. It does not read
the dataset. A prepared corpus must also pass content and capacity checks before
execution; the runner performs those checks automatically before reserving time.

The [final-evaluation guide](FINAL_EVALUATION.md) documents the pending workflow
that was completed during verification. It does not authorize a new holdout
evaluation on C4. The historical preliminary data recipe has no holdout split.

Passing these checks establishes execution/correctness within their stated
scope. It does not establish full-C4 convergence, a quality advantage, or less
physical GPU/network bandwidth at equal quality. Follow the separately proposed
[research plan](SCALING_PLAN.md) only if later authorized.

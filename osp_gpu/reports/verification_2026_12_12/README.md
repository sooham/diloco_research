# Verification only — 2026-12-12

The user's latest instruction was to verify that the implementation works and
not run longer training. **All 38 selected verification tests passed in 134.547
seconds**, with no failures or skips, on the existing two-RTX-5070 `vastai` host.
No longer C4 training, new C4 download, or C4 holdout evaluation was performed.
No model execution or C4 preparation occurred on the Mac.

Runtime source: `ef1a7bf` (subsequent documentation/evidence changes do not change
root Python runtime bytes). Local and server source hashes matched. Exact source,
test/log hashes, environment versions, and final resource observations are in
[verification.json](verification.json). The complete log is
[osp-verification-only-tests.log](osp-verification-only-tests.log).

## What passed

- Native DDP matched manual averaging within the existing numerical tolerance;
  interrupted/uninterrupted DDP fixture state hashes matched exactly.
- Tiny BF16/FlashAttention Transformer fixtures ran R, D2, and C2 successfully,
  including the explicit combined assignment used by the preliminary C4 config.
- Accumulated gradients matched full-batch updates, including an uneven tail.
- Sharded preparation/read tests covered identical packed IDs, interrupted
  preparation, corruption rejection, contexts across shards, and bounded mappings.
- Configuration tests checked common full-model/data settings and rejection of
  unintended data cycling.
- The new bounded final-evaluation path restored CPU/CUDA fixture checkpoints
  and evaluated the full union model for R/D/C. Training state and original
  checkpoint/report/ledger bytes were unchanged; retry attempts were rejected.

The final-evaluation fixture deliberately put identical text in separate monitor
and holdout fixture files. Their losses matched exactly, checking the same full
model and prefix through both evaluation paths. This is a correctness fixture,
not a scientifically independent holdout result. Its jobs used two optimizer
updates and temporary artifacts. Six selection/failure tests and three static
checks also passed separately before the combined selection; the earlier log is
[osp-final-selection-tests.log](osp-final-selection-tests.log).

## Existing C4 cache

The current host's prepared cache passed content verification and capacity checks
for all three preliminary configurations. Its manifest hash matches the earlier
record: `e7285d76a609945516b05702d2131dbc645612a66fa2c1923b5748ac1b35b221`.
It contains 125,165,564 training token IDs and 244,991 monitor token IDs. Metadata
validation confirmed the shared 59,905,024-parameter full model, two workers,
512 sequences per worker, and 1,024-token context. This check constructed no
paper-sized model. See [osp-current-data-check.json](osp-current-data-check.json).

## Host and scope limits

The SSH endpoint changed since the preliminary runs, and `/workspace/osp-runs`
is absent on the current endpoint. The original checkpoint files therefore could
not be reverified here. Their prior verification and measured C4 results remain
historical records in [preliminary_c4](../preliminary_c4/README.md); no replacement
research run was started. Current restart/evaluation checks used fresh tiny
fixture checkpoints.

Initial NVIDIA telemetry showed 100% utilization despite no listed GPU processes.
A bounded arithmetic check passed on both GPUs, all selected CUDA tests passed,
and final readings showed both GPUs idle at 1 MiB each. No memory-limit failures
were reported. This session establishes no throughput or physical-bandwidth claim.

These checks verify the listed execution and correctness paths. They do not
establish full-C4 convergence, a quality advantage, or less communication to equal
quality. Longer comparison configurations remain proposals and were not executed.
Use [VERIFY.md](../../VERIFY.md) to reproduce this verification selection and
[FINAL_EVALUATION.md](../../FINAL_EVALUATION.md) for the completed evaluation workflow.

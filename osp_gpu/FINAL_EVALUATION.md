# One final holdout evaluation

`python -m osp_gpu.final_evaluation` evaluates the **full union model** from a
completed run's selected checkpoint. It restores the existing worker states and
uses the existing evaluator, without advancing training or writing a new model
checkpoint. This is a separate, bounded evaluation attempt, not a training run.

Training automatically evaluates `monitor` only. A future study can prepare a
separate `dataset.splits.holdout` in the original data recipe and reserve it for
this command. The checkpoint must use the current frozen runtime source and
must be named by an intact, completed training report and ledger. Paused/failed
runs and arbitrary intermediate checkpoints are rejected.

## Select before executing

On the Linux GPU server, after the study's stopping rule has selected its
checkpoint, create a reviewable selection record:

```sh
python -m osp_gpu.final_evaluation select \
  --run /workspace/osp-runs/STUDY/ARM \
  --protocol /workspace/osp-plans/STUDY/protocol.md \
  --seconds 300 --rss-bytes 34359738368
```

Replace the example paths and limits with the study's chosen values. This step
hashes the checkpoint files and checks metadata, but constructs no model and
computes no holdout loss. It copies the protocol and writes
`holdout/selection.json` beneath the training run. The record binds:

- The training report, configuration/source identity, selected checkpoint, and data manifest.
- The `holdout` split and fixed prefix: `execution.evaluation_segments` contexts,
  using the trained model's context length and evaluation batch size.
- The study protocol's exact bytes and a separate time/RSS limit.
- The training step, quality target, and whether that target was attained.

The same evaluation device, precision, and full-model architecture are retained.
Check the selection before executing it. The protocol should already describe
the stopping rule, seeds, quality tolerance, comparison, and interpretation of
misses. Copying a protocol here does **not** prove it was frozen before training;
retain its prospective source/configuration freeze separately.

## Execute one bounded attempt

When final evaluation is in scope for the study:

```sh
python -m osp_gpu.final_evaluation run --run /workspace/osp-runs/STUDY/ARM
```

There is no automatic transition from training to holdout evaluation. The
command verifies corpus contents before reserving the attempt, then restores
the checkpoint and evaluates the fixed holdout prefix once. It checks afterward
that model, reference, momentum, optimizer state, and step hashes are unchanged.
No optimizer update is performed. Worker restoration retains the usual training
memory footprint; budget for the full evaluator too.

Results appear in `holdout/attempt/report.json`, with a separate `ledger.json`
and `session-1.log`. They include loss, target count/unit, perplexity, estimated
evaluation FLOPs, resource peaks, and separately counted evaluation traffic.
The ledger records supervised elapsed time and the sampled aggregate RSS peak.
Content verification time is recorded outside that supervised allocation.
The original training report, ledger, and checkpoint files are unchanged.

The attempt is consumed even if execution fails or is interrupted. There is no
retry or resume through this command. A rejected preflight that has not reserved
an attempt does not count as a model evaluation. Preserve the selection and
attempt directory: the once-only rule is enforced per preserved run directory,
not against a user deleting/copying records or calling the low-level evaluator
directly. Do not bypass it to choose a favorable holdout result.

## Interpret the result within the study

A completed evaluation is an integrity/execution result, not an automatic
scientific pass. If training missed its configured Q, the selection retains
`quality_target_attained=false`; its holdout loss cannot turn that miss into an
eligible bytes-to-Q result. With no Q configured, this is an endpoint evaluation.
Failures remain censored/incomplete according to the study protocol.

Use a common holdout prefix across compared arms and seeds. Keep final evaluation
costs visible alongside training and monitoring costs. NCCL operand bytes are
tensor volume, not physical PCIe or network traffic. A once-only evaluation by
itself does not establish equal-quality communication savings.

The historical preliminary C4 runs did not prepare a holdout and use an earlier
source freeze. This workflow does not retroactively evaluate or change them.
See [SCALING_PLAN.md](SCALING_PLAN.md) for the larger research design; the current
user instruction authorizes verification only, not longer training runs.

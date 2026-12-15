# Phase A · Correctness and feasibility

All four tiny configurations and eight probes passed on four RTX 5090 GPUs. The [research plan](../../RESEARCH_PLAN.md) ranks training budgets only. Seed 17 and these probe losses are excluded from target calibration.

## Reconstruction checks

| Fixture | Monitor loss | Independent loss | Absolute difference | Exact restart |
|---|---:|---:|---:|---|
| A-tiny-100-C50 | 10.36950464 | 10.36944580 | 5.88e-05 | — |
| A-tiny-100-D50 | 10.36950464 | 10.36944580 | 5.88e-05 | — |
| A-tiny-50-C4 | 10.38984880 | 10.38970947 | 0.000139 | Passed |
| A-tiny-75-C4 | 10.38982277 | 10.38934326 | 0.00048 | Passed |

State hashes matched before and after monitoring. Full-coverage D50 and combined H50 had identical released state hashes and losses. Partial arms passed holder means, checkpoint agreement, missing-tensor routing and interrupted restart checks.

## Short probes

Training totals cover four synchronizations. The last column reports one evaluation and is excluded from training communication. Full replicas exchange no weights.

| Probe | Targets trained | Training TFLOPs | Training GB | Blocks received by rank 0 | Evaluation MB per pass |
|---|---:|---:|---:|---:|---:|
| [A-150M-D4-p100](runs/A-150M-D4-p100/) | 1,048,576 | 1109.513 | 14.5134 | 0 | 0.000 |
| [A-150M-C4-p75](runs/A-150M-C4-p75/) | 1,048,576 | 877.241 | 10.5931 | 3 | 122.508 |
| [A-150M-C4-p50](runs/A-150M-C4-p50/) | 1,048,576 | 644.968 | 6.6729 | 6 | 245.017 |
| [A-150M-R-p100](runs/A-150M-R-p100/) | 262,144 | 277.378 | 14.5134 | 0 | 0.000 |
| [A-150M-O-p50](runs/A-150M-O-p50/) | 262,144 | 161.243 | 6.6729 | 6 | 245.017 |
| [A-400M-D4-p100](runs/A-400M-D4-p100/) | 1,048,576 | 2684.632 | 37.3372 | 0 | 0.000 |
| [A-400M-C4-p75](runs/A-400M-C4-p75/) | 1,048,576 | 2090.798 | 26.4644 | 3 | 339.775 |
| [A-400M-C4-p50](runs/A-400M-C4-p50/) | 1,048,576 | 1496.964 | 15.5916 | 6 | 679.551 |

See [probes.csv](probes.csv), [fixture checks](checks.json) and [resource projections](projections.json). Each transfer counts one FP32 payload and two submitted operands. Physical link traffic is unmeasured. Time projections are feasibility checks only.

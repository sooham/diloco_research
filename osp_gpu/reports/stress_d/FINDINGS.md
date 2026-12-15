## What failed

Every confirmation reached its frozen monitor target. In all six paired comparisons with the cheapest qualifying DiLoCo baseline, H200, combined used fewer modeled training bytes and had higher held-out loss. Across the three reference intervals, **all 18 paired holdout differences favored full DiLoCo**. Three seeds give limited precision, yet each of the six architecture-by-interval comparisons exceeded the maximum individual gap on at least one seed as well as the upper-bound limit.

| Model | Median modeled saving | Median operand saving | Median FLOP change | Median token change | Mean held-out gap vs H200 | 90% upper bound | Largest gap vs H200 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 150M | 28.9% | 8.1% | −10.2% | +54.5% | +0.0968 | +0.1196 | +0.1155 |
| 400M | 27.9% | 2.7% | −3.7% | +72.7% | +0.0448 | +0.0604 | +0.0613 |

**The stopping rule explains part of the discrepancy.** One arm can improve much more than another between the first and second qualifying observations. At 150M, H200 ended 0.139–0.143 nats below Q. The combined arm ended only 0.021–0.070 below Q. At 400M the same pattern appeared on all three paired seeds. The median monitor gaps were +0.1026 and +0.0398 respectively. The gaps were already visible before holdout, so these measurements alone do not establish worse generalization at an identical monitor loss.

**The accounting convention matters.** Reducing the number of holders from four to two reduces the assumed cost per training tensor more than it reduces the sum of submitted operands. The modeled savings cleared 20% at both scales, while the median operand savings were below 10%. No experiment here measures physical-link savings. Excluding validation expense cannot correct the quality gap.

**Operational context.** Median peak allocated GPU memory for combined and H200 was 6.78 and 11.67 GiB at 150M and 9.15 and 16.23 GiB at 400M. Median supervised durations to the actual endpoints were 341 and 343 seconds, then 762 and 750 seconds. They include initialization, monitoring and checkpointing and serve only as feasibility diagnostics.

**Implication.** The evidence argues against adopting fixed 50% H200 at these stopping points. The [150M](../stress_b_150m/) and [400M](../stress_c_400m/) screens suggested 75% may retain quality over a wider range of budgets. Stage E separately tests this possibility, adds a full-model H400 challenger and checks later losses. It cannot revise the Stage D choices or supply fresh-seed holdout evidence for a different candidate.

## Integrity and order

[Selections](protocol/selections.json) and all permutations were frozen before seed 202. B9 and C9 remain the choices even excluding the [C6 screening supervision exception](../stress_c_400m/runs/C6/). Each confirmation stopped at its first qualifying pair. The [holdout gate](protocol/holdouts.json) bound all 24 checkpoints before any held-out scoring. All 24 evaluations preserved the selected training state. The existing final evaluator assembled each union once on a separate evaluator process on GPU 0. Its snapshot communication is excluded from every training comparison.

The Stage E design was fixed before D. The separate extension follows confirmation here because inserting its projected 12.7 hours before confirmation would exceed the original A–D deadline.

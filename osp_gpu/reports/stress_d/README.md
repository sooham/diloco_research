# Stage D · Independent confirmation on English C4

**Deprioritize this fixed-mask approach for the tested budgets.**

**150M · B9** used 50% coverage and H200. The [frozen target](protocol/B-Q.json) was **4.226129** nats/token. The median modeled training transfer ratio was **0.711×**. Combined training used fewer modeled bytes in 3/3 seeds. Median ratios were 0.919× for training NCCL operands, 0.898× for training FLOPs and 1.545× for training targets. The joint result was **screen failed**. The arm met the transfer requirement and met both resource limits. 0/3 paired quality checks passed. D200 dominated in 0/3 seeds.

**400M · C9** used 50% coverage and H200. The [frozen target](protocol/C-Q.json) was **4.116970** nats/token. The median modeled training transfer ratio was **0.721×**. Combined training used fewer modeled bytes in 3/3 seeds. Median ratios were 0.973× for training NCCL operands, 0.963× for training FLOPs and 1.727× for training targets. The joint result was **screen failed**. The arm met the transfer requirement and met both resource limits. 0/3 paired quality checks passed. D200 dominated in 0/3 seeds.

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

The [seed-101 selections](protocol/selections.json) fixed the coverage, interval and target before seeds 202, 303 and 404. Each arm stopped after the first two consecutive full-model monitor losses at or below Q, 200 local updates apart, or at its step cap. All arms used 65,536 training targets per update and the same linear warmup from 0.0000004 to 0.0004 over 1,000 updates, followed by a constant rate. Only training costs enter the ratios. Validation and reconstruction costs remain separate diagnostics in each monitor CSV.

## Cost through the second qualifying observation

Divide each combined cost by the cost of the qualifying DiLoCo arm with the fewest modeled training bytes on that seed. The same denominator arm applies across columns. A positive monitor gap means combined loss was higher at qualification. A ratio with fewer than three references is descriptive only.

| Scale | Seed | Combined | Cheapest | Refs | Transfer | Operands | FLOPs | Targets | Monitor gap |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| 150M | 202 | B9 | B3 | 3/3 | 0.627 | 0.811 | 0.793 | 1.364 | +0.11833 |
| 150M | 303 | B9 | B3 | 3/3 | 0.752 | 0.973 | 0.951 | 1.636 | +0.10259 |
| 150M | 404 | B9 | B3 | 3/3 | 0.711 | 0.919 | 0.898 | 1.545 | +0.07201 |
| 400M | 202 | C9 | C3 | 3/3 | 0.752 | 1.014 | 1.004 | 1.800 | +0.03051 |
| 400M | 303 | C9 | C3 | 3/3 | 0.721 | 0.973 | 0.963 | 1.727 | +0.03977 |
| 400M | 404 | C9 | C3 | 3/3 | 0.683 | 0.922 | 0.912 | 1.636 | +0.05815 |

![Training ratios by scale and seed](plots/ratios.png)

Require the median modeled transfer ratio to be at most 0.80 with every ratio below 1. Median training FLOP and target ratios must be at most 1.10 and 1.80. A synchronized tensor of size *s* with *k* holders costs 2(*k*−1)*s* modeled bytes and *k*·*s* submitted NCCL operand bytes. Physical link traffic is unknown.

## Full-model monitor endpoints

![Training bytes and final monitor gaps from Q](plots/qualification.png)

| Run | Order | Outcome | Step | Last two losses | GB | Operand GB | PFLOPs | Targets, M |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| [D-B-202-B1](runs/D-B-202-B1/) | 1 | Reached Q | 1,800 | 4.1410, 4.0621 | 130.62 | 87.08 | 124.82 | 117.96 |
| [D-B-202-B2](runs/D-B-202-B2/) | 3 | Reached Q | 2,000 | 4.1399, 4.0675 | 72.57 | 48.38 | 138.69 | 131.07 |
| [D-B-202-B3](runs/D-B-202-B3/) | 2 | Reached Q | 2,200 | 4.1533, 4.0869 | 39.91 | 26.61 | 152.56 | 144.18 |
| [D-B-202-B9](runs/D-B-202-B9/) | 4 | Reached Q | 3,000 | 4.2187, 4.2052 | 25.02 | 21.58 | 120.93 | 196.61 |
| [D-B-303-B1](runs/D-B-303-B1/) | 4 | Reached Q | 1,800 | 4.1405, 4.0607 | 130.62 | 87.08 | 124.82 | 117.96 |
| [D-B-303-B2](runs/D-B-303-B2/) | 1 | Reached Q | 2,000 | 4.1387, 4.0684 | 72.57 | 48.38 | 138.69 | 131.07 |
| [D-B-303-B3](runs/D-B-303-B3/) | 2 | Reached Q | 2,200 | 4.1475, 4.0835 | 39.91 | 26.61 | 152.56 | 144.18 |
| [D-B-303-B9](runs/D-B-303-B9/) | 3 | Reached Q | 3,600 | 4.1888, 4.1861 | 30.03 | 25.90 | 145.12 | 235.93 |
| [D-B-404-B1](runs/D-B-404-B1/) | 1 | Reached Q | 1,800 | 4.1486, 4.0677 | 130.62 | 87.08 | 124.82 | 117.96 |
| [D-B-404-B2](runs/D-B-404-B2/) | 4 | Reached Q | 2,000 | 4.1390, 4.0717 | 72.57 | 48.38 | 138.69 | 131.07 |
| [D-B-404-B3](runs/D-B-404-B3/) | 3 | Reached Q | 2,200 | 4.1508, 4.0842 | 39.91 | 26.61 | 152.56 | 144.18 |
| [D-B-404-B9](runs/D-B-404-B9/) | 2 | Reached Q | 3,400 | 4.2070, 4.1562 | 28.36 | 24.46 | 137.05 | 222.82 |
| [D-C-202-C1](runs/D-C-202-C1/) | 1 | Reached Q | 1,800 | 4.0538, 3.9989 | 336.03 | 224.02 | 302.02 | 117.96 |
| [D-C-202-C2](runs/D-C-202-C2/) | 3 | Reached Q | 1,800 | 4.1038, 4.0365 | 168.02 | 112.01 | 302.02 | 117.96 |
| [D-C-202-C3](runs/D-C-202-C3/) | 2 | Reached Q | 2,000 | 4.1166, 4.0509 | 93.34 | 62.23 | 335.57 | 131.07 |
| [D-C-202-C9](runs/D-C-202-C9/) | 4 | Reached Q | 3,600 | 4.1044, 4.0814 | 70.16 | 63.08 | 336.81 | 235.93 |
| [D-C-303-C1](runs/D-C-303-C1/) | 2 | Reached Q | 1,800 | 4.0493, 3.9868 | 336.03 | 224.02 | 302.02 | 117.96 |
| [D-C-303-C2](runs/D-C-303-C2/) | 4 | Reached Q | 1,800 | 4.1141, 4.0379 | 168.02 | 112.01 | 302.02 | 117.96 |
| [D-C-303-C3](runs/D-C-303-C3/) | 3 | Reached Q | 2,200 | 4.0557, 4.0027 | 102.68 | 68.45 | 369.13 | 144.18 |
| [D-C-303-C9](runs/D-C-303-C9/) | 1 | Reached Q | 3,800 | 4.0609, 4.0425 | 74.06 | 66.59 | 355.52 | 249.04 |
| [D-C-404-C1](runs/D-C-404-C1/) | 1 | Reached Q | 1,800 | 4.0468, 3.9809 | 336.03 | 224.02 | 302.02 | 117.96 |
| [D-C-404-C2](runs/D-C-404-C2/) | 3 | Reached Q | 1,800 | 4.1099, 4.0353 | 168.02 | 112.01 | 302.02 | 117.96 |
| [D-C-404-C3](runs/D-C-404-C3/) | 2 | Reached Q | 2,200 | 4.0572, 4.0010 | 102.68 | 68.45 | 369.13 | 144.18 |
| [D-C-404-C9](runs/D-C-404-C9/) | 4 | Reached Q | 3,600 | 4.0907, 4.0592 | 70.16 | 63.08 | 336.81 | 235.93 |

Order is the frozen position within each model and seed. Decimal GB are cumulative through the displayed endpoint. Costs at a missed cap do not enter ratios. Missing evidence contributes no training or quality result. See [endpoints](endpoints.csv) and [ratios](ratios.csv).

## Once-only holdout check

Verified 24/24 frozen checkpoint evaluations. Each scored 524,288 held-out targets. The [holdout table](holdout.csv) contains absolute losses and perplexities, including diagnostic endpoints that missed Q. Only qualifying pairs enter the differences below.

![Held-out differences by seed and reference](plots/holdout.png)

| Scale | Reference | 202 | 303 | 404 | Mean | Sample SD | 90% upper | Max | Check |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 150M | D50 | +0.14620 | +0.12617 | +0.09247 | +0.12161 | 0.02715 | +0.15117 | +0.14620 | Unmet |
| 150M | D100 | +0.14102 | +0.11852 | +0.09119 | +0.11691 | 0.02495 | +0.14407 | +0.14102 | Unmet |
| 150M | D200 | +0.11546 | +0.10076 | +0.07407 | +0.09676 | 0.02098 | +0.11960 | +0.11546 | Unmet |
| 400M | D50 | +0.08824 | +0.05738 | +0.07774 | +0.07445 | 0.01569 | +0.09153 | +0.08824 | Unmet |
| 400M | D100 | +0.04821 | +0.00644 | +0.02860 | +0.02775 | 0.02090 | +0.05050 | +0.04821 | Unmet |
| 400M | D200 | +0.03531 | +0.03782 | +0.06125 | +0.04480 | 0.01431 | +0.06037 | +0.06125 | Unmet |

For each reference, subtract DiLoCo loss from combined loss in nats/token. Require the mean plus 1.8856 times the sample SD divided by √3 to be at most 0.02 and every difference to be at most 0.04. Three seeds give limited precision. A wide bound can leave the quality claim unresolved even when all observed differences are small. Partial means are descriptive. Bounds and decisions require all four eligible endpoints and holdouts in every seed.

D200 dominance separately requires no higher modeled training transfer, training FLOPs, monitor loss or holdout loss than the chosen combined arm on the same seed. See the [paired checks](paired.csv), [decisions](decisions.json), [selection hashes](protocol/holdouts.json) and [exported evidence](holdout/).

## Reproduction

The [plan](../../RESEARCH_PLAN.md), [matrix](protocol/matrix.json), [run logs](runs/) and [TensorBoard events](tensorboard/) document the study. From the repository root, verify the exported tables with Python or rebuild the figures with Matplotlib. The commands read exported metrics only and never launch evaluation.

```sh
python -m osp_gpu.scripts.confirmation_report --directory osp_gpu/reports/stress_d --stage D-holdout --verify
python -m osp_gpu.scripts.confirmation_report --directory osp_gpu/reports/stress_d --stage D-holdout
```

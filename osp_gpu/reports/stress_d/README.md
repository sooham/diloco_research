# Stage D · Independent confirmation on English C4

**Training comparison only.** The final decision requires the once-only holdout checks.

**150M · B9** used 50% coverage and H200. The [frozen target](protocol/B-Q.json) was **4.226129** nats/token. The median modeled training transfer ratio was **0.711×**. Combined training used fewer modeled bytes in 3/3 seeds. Median ratios were 0.919× for training NCCL operands, 0.898× for training FLOPs and 1.545× for training targets.

**400M · C9** used 50% coverage and H200. The [frozen target](protocol/C-Q.json) was **4.116970** nats/token. The median modeled training transfer ratio was **0.721×**. Combined training used fewer modeled bytes in 3/3 seeds. Median ratios were 0.973× for training NCCL operands, 0.963× for training FLOPs and 1.727× for training targets.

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

## Reproduction

The [plan](../../RESEARCH_PLAN.md), [matrix](protocol/matrix.json), [run logs](runs/) and [TensorBoard events](tensorboard/) document the study. From the repository root, verify the exported tables with Python or rebuild the figures with Matplotlib. The commands read exported metrics only and never launch evaluation.

```sh
python -m osp_gpu.scripts.confirmation_report --directory osp_gpu/reports/stress_d --stage D --verify
python -m osp_gpu.scripts.confirmation_report --directory osp_gpu/reports/stress_d --stage D
```

# Stage E · 150M · English C4 · seed 101

No available combined trajectory qualified at Q4.
All four references qualified. The cheapest was E4 with 83.45 GB. No combined arm met all three Q4 thresholds.

Each trajectory starts from step zero with the expanded four-shard cache. This single-seed extension tests whether savings persist at lower losses. It uses no holdout data and cannot change the independently selected Stage D candidates.

## What the longer runs showed

**Every full-model interval reached Q4. No partial model produced even one observation at or below 3.612487.** All 12 runs completed 10,000 updates. The closest combined observation was 3.634665 at the last step of E7 (75% H200), 0.02218 nats/token above Q4. The cheapest reference, full DiLoCo H400 (E4), qualified at 9,200 updates with loss 3.59932. The combined cost to Q4 is unknown beyond the cap. There is no saving to report at Q4.

**The longer full-model interval changed the comparison.** At almost the same modeled training transfer, E4 had already qualified while the 50% H200 arm (E11) had exhausted its updates.

| Observation | Step | Modeled GB | Submitted operand GB | Monitor loss |
|---|---:|---:|---:|---:|
| Full H400 at Q4 | 9,200 | 83.45 | 55.63 | 3.5993 |
| 50% H200 at cap | 10,000 | 83.41 | 71.94 | 3.9359 |
| Full H400 at cap | 10,000 | 90.71 | 60.47 | 3.5830 |

At the strict 83.41 GB limit, the last affordable E4 observation was step 8,800 at 79.82 GB and 3.6120. That was only its first qualifying observation. Comparing both endpoints at 10,000 steps, E11 used 8.0% less modeled transfer and 41.9% fewer estimated training FLOPs, submitted 19.0% more NCCL operands and scored 0.3529 nats/token worse. Full H400 gave substantially lower loss, while E11 retained a compute advantage.

**75% coverage held up longer.** All four 75% runs reached Q3. The four 50% runs reached only Q1. The cheapest combined arm at Q1–Q3 was 75% H400 (E8). Its modeled savings fell from 16.6% at Q1 and Q2 to 2.7% at Q3. At Q3 it needed 9,600 updates against 7,200 and submitted 6.3% more operands. A separate [single-observation match](anchors.csv) shows a narrow early opportunity. E8 first matched E4's qualifying Q2 loss at 6,000 updates, saving 21.8%. The scheduled two-observation comparison needed 6,400 and missed the 20% requirement. No combined arm matched E4's qualifying Q4 loss.

**At fixed budgets the lead changed hands.** E8 beat E4 by 0.0265 nats/token at 29.03 GB. Full DiLoCo led at the other five transfer budgets and the corresponding five operand budgets. That pattern persisted when requiring trajectories to reach each spending limit. At 25% of common compute, E5 beat E1 by 0.1494, with 1,600 versus 1,200 actual steps and 87.0% versus 82.6% budget use. At 100%, full DiLoCo led by 0.0389. On the longer range shared with 75% coverage the final lead was 0.0445.

**A temporary loss spike affected H400 at all three coverages.** Between 4,000 and 4,400 updates the full-model loss jumped from 3.872 to 4.867 for DiLoCo, 3.919 to 4.861 at 75%, and 4.190 to 5.153 at 50%. The 50% arm peaked at 5.419 one observation later. All three recovered below their step-4,000 losses by 5,600. The [round diagnostics](diagnostics.csv) show falling mean training losses and falling mean block drift through step 4,400. The partial models' local monitor scores also worsened. No shorter interval showed the same jump. The event affected a full replica too, so reconstruction alone cannot explain it. One seed cannot isolate the cause. The matching analysis retains every observation, including those temporary regressions.

**Feasibility.** The 12 supervised sessions totaled 3.97 hours. Peak allocated GPU memory was 11.67 GiB at full coverage, 9.23 GiB at 75% and 6.78 GiB at 50%. These measurements describe this host. They do not determine selection.

## Targets and qualifying costs

For each target, take the median of four DiLoCo losses at the specified calibration step and add 0.02. Count training through the second consecutive observation at or below the target. Bold Q4 is primary. Ratios with missing references are partial.

| Target | Step | Loss target | D qualified | Cheapest D | Cheapest combined | Transfer ratio |
|---|---:|---:|---:|---|---|---:|
| Q1 | 2,000 | 4.113763 | 4/4 | E4 | E8 | 0.834× |
| Q2 | 4,000 | 3.787985 | 4/4 | E4 | E8 | 0.834× |
| Q3 | 6,000 | 3.678531 | 4/4 | E4 | E8 | 0.973× |
| **Q4** | 8,000 | 3.612487 | 4/4 | E4 | — | — |
| Q5 | 9,200 | 3.591305 | 4/4 | E4 | — | — |

### Q4 by configuration

The screen requires ratios of at most 0.80 for transfer, 1.10 for training FLOPs and 1.80 for training targets against the same cheapest qualifying DiLoCo arm. The H400 column instead uses only DiLoCo H400 as the reference. The gap is observed loss minus the cheapest qualifying reference’s loss. A positive gap means higher loss.

| Run | Coverage | H | Step or status | Loss | GB | Transfer | FLOPs | Tokens | Operands | Gap | vs H400 | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| [E1](runs/E-150M-01/) | 100% | 50 | 7600 | 3.5954 | 551.51 | 6.609× | 0.826× | 0.826× | 6.609× | -0.0040 | — | — |
| [E2](runs/E-150M-02/) | 100% | 100 | 7600 | 3.5901 | 275.75 | 3.304× | 0.826× | 0.826× | 3.304× | -0.0092 | — | — |
| [E3](runs/E-150M-03/) | 100% | 200 | 8000 | 3.5977 | 145.13 | 1.739× | 0.870× | 0.870× | 1.739× | -0.0017 | — | — |
| [E4](runs/E-150M-04/) | 100% | 400 | 9200 | 3.5993 | 83.45 | 1.000× | 1.000× | 1.000× | 1.000× | 0.0000 | — | — |
| [E5](runs/E-150M-05/) | 75% | 50 | unreached | — | — | — | — | — | — | — | — | — |
| [E6](runs/E-150M-06/) | 75% | 100 | unreached | — | — | — | — | — | — | — | — | — |
| [E7](runs/E-150M-07/) | 75% | 200 | unreached | — | — | — | — | — | — | — | — | — |
| [E8](runs/E-150M-08/) | 75% | 400 | unreached | — | — | — | — | — | — | — | — | — |
| [E9](runs/E-150M-09/) | 50% | 50 | unreached | — | — | — | — | — | — | — | — | — |
| [E10](runs/E-150M-10/) | 50% | 100 | unreached | — | — | — | — | — | — | — | — | — |
| [E11](runs/E-150M-11/) | 50% | 200 | unreached | — | — | — | — | — | — | — | — | — |
| [E12](runs/E-150M-12/) | 50% | 400 | unreached | — | — | — | — | — | — | — | — | — |

## Quality at fixed training budgets

Each eligible arm contributes its latest actual observation inside the limit. Only FLOPs allow 0.001% relative rounding tolerance. No losses are interpolated. The second transfer comparison excludes trajectories whose full run cannot spend that budget. A capped arm may otherwise leave a large share unused.

| Budget | Best DiLoCo | Best combined | DiLoCo reaching budget | Combined reaching budget |
|---|---|---|---|---|
| 100.77 PFLOPs · all | E1 · 4.3760 | E5 · 4.2266 | E1 · 4.3760 | E5 · 4.2266 |
| 201.55 PFLOPs · all | E1 · 3.8517 | E5 · 3.8546 | E1 · 3.8517 | E5 · 3.8546 |
| 302.32 PFLOPs · all | E1 · 3.7335 | E5 · 3.7656 | E1 · 3.7335 | E5 · 3.7656 |
| 403.10 PFLOPs · all | E1 · 3.6594 | E5 · 3.6983 | E1 · 3.6594 | E5 · 3.6983 |
| 137.07 PFLOPs · 75–100% | E1 · 4.1306 | E5 · 4.0048 | E1 · 4.1306 | E5 · 4.0048 |
| 274.13 PFLOPs · 75–100% | E1 · 3.7632 | E5 · 3.7832 | E1 · 3.7632 | E5 · 3.7832 |
| 411.20 PFLOPs · 75–100% | E1 · 3.6594 | E5 · 3.6983 | E1 · 3.6594 | E5 · 3.6983 |
| 548.27 PFLOPs · 75–100% | E2 · 3.5901 | E7 · 3.6347 | E2 · 3.5901 | E7 · 3.6347 |
| 29.03 GB payload | E4 · 3.9452 | E8 · 3.9187 | E4 · 3.9452 | E8 · 3.9187 |
| 58.05 GB payload | E4 · 3.6826 | E8 · 3.6860 | E4 · 3.6826 | E8 · 3.6860 |
| 87.08 GB payload | E4 · 3.5910 | E8 · 3.6490 | E4 · 3.5910 | E7 · 3.7362 |
| 174.16 GB payload | E3 · 3.5650 | E7 · 3.6347 | E3 · 3.5650 | E6 · 3.7228 |
| 261.24 GB payload | E3 · 3.5559 | E7 · 3.6347 | E2 · 3.6060 | E6 · 3.6424 |
| 348.32 GB payload | E3 · 3.5559 | E7 · 3.6347 | E2 · 3.5561 | E5 · 3.7242 |
| 19.35 GB operands | E4 · 3.9452 | E8 · 3.9187 | E4 · 3.9452 | E8 · 3.9187 |
| 38.70 GB operands | E4 · 3.6826 | E8 · 3.7004 | E4 · 3.6826 | E8 · 3.7004 |
| 58.05 GB operands | E4 · 3.5910 | E8 · 3.6490 | E4 · 3.5910 | E7 · 3.7483 |
| 116.11 GB operands | E3 · 3.5650 | E7 · 3.6347 | E3 · 3.5650 | E6 · 3.7369 |
| 174.16 GB operands | E3 · 3.5559 | E7 · 3.6347 | E2 · 3.6060 | E6 · 3.6606 |
| 232.21 GB operands | E3 · 3.5559 | E7 · 3.6347 | E2 · 3.5561 | E5 · 3.7354 |

## Figures

### Full-model loss over modeled training transfer

![Full-model loss over modeled training transfer](plots/transfer.png)

### Training GB and savings at Q1–Q5

![Training GB and savings at Q1–Q5](plots/costs.png)

### Actual qualifying loss gaps

![Actual qualifying loss gaps](plots/gaps.png)

### Transfer ratios at matched observed losses

![Transfer ratios at matched observed losses](plots/matched.png)

### Full-model loss over training compute

![Full-model loss over training compute](plots/compute.png)

### IsoFLOPs at both sets of budgets

![IsoFLOPs at both sets of budgets](plots/flops.png)

### IsoCommunication by modeled training transfer

![IsoCommunication by modeled training transfer](plots/communication.png)

### IsoCommunication by training NCCL operands

![IsoCommunication by training NCCL operands](plots/operands.png)

## Reproduction and scope

Verified 12 training endpoints with 312 full-model observations. Each step consumes 65,536 training targets. Monitoring uses a separate 524,288 targets every 400 updates, including step zero. Rank 0 receives the missing tensors for partial models. The 1,000-update linear warmup is followed by constant 0.0004. Coverage and H never change within a run.

Training transfer counts 2(k−1) copies of each FP32 tensor held on k workers. NCCL operands count k copies. Physical traffic is unmeasured. Evaluation work, memory and time have zero weight in all budget comparisons.

The [calibration record](protocol/150M-Q.json) binds the reference reports and five thresholds. The [matrix](protocol/matrix.json) binds architecture, source, assignments and planned costs. The [per-run evidence](runs/) includes session logs, checkpoint manifests and telemetry. [TensorBoard events](tensorboard/) are published separately.

The numerical evidence includes [curves](curves.csv), [endpoints versus H400](endpoints.csv), [all crossings](to_q.csv), [all reference pairs at Q](at_q.csv), [single-observation loss matches](anchors.csv), [budget use](budgets.csv), [best available and restricted losses](frontiers.csv) and [shared spending ranges](pairs.csv). In the pair table the loss difference is right minus left. [Evaluation diagnostics](diagnostics.csv) and [resource measurements](resources.csv) stay separate.

From the repository root run the following offline verification.

```sh
python -m osp_gpu.extended.report --scale 150M --verify
```

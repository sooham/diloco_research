# Phase C · 400M training budgets on English C4 · seed 101

**C9 (Combined 50% H200)** reached the full-model quality target at step 3,600 with **70.16 GB** of modeled training traffic. **C3 (DiLoCo H200)** was the cheapest qualifying DiLoCo reference at 93.34 GB through step 2,000. The combined arm's modeled training traffic was **24.8% lower** (0.752×). This seed meets the proposed 20% saving in modeled training transfer. The threshold corresponds to 74.67 GB. Through qualification, C9's estimated training compute was 0.4% higher and its training token count was 80.0% higher relative to C3. Its training NCCL operand volume was 1.4% higher (63.08 versus 62.23 GB).

This is an exploratory single-seed screen under the [revised plan](../../RESEARCH_PLAN.md). The training-only rule was adopted after earlier screening data were seen. Independent confirmation and held-out quality remain open.

## What the 400M screen establishes

**The 50% H200 mask retained the modeled communication advantage at the larger scale, with a higher data cost.** It took 18 synchronizations against 10 for full DiLoCo H200. Each modeled synchronization was 58.2% cheaper. That offset the additional updates for modeled transfer, while NCCL training operands rose from 62.23 to 63.08 GB. Physical traffic remains unmeasured.

**Evidence exception.** C6's [supervisor record](runs/C6/README.md) is incomplete. The launcher exited during training. The same uninterrupted child finished all 3,200 updates. The replacement supervisor recorded a 34.37-second telemetry gap and could not recover the child's OS exit code. The report, every round, all 17 monitor observations, TensorBoard and checkpoint hashes passed independent checks. C6 is included with that limitation. **Excluding C6 preserves the C9 selection** and the three DiLoCo references. It changes the best combined result at the smaller communication budget, where C9 scores 4.0048 and loses to C3.

### How sensitive is the result to quality?

C9 qualified at 4.0618, 0.0171 above C3's 4.0447. At step 3,800 it reached 4.04462, the first observation matching or beating C3's actual qualifying loss. The [additional check](reference_loss.csv) gives 74.06 GB, a 20.7% modeled saving. At this closer match, training tokens were 90% higher, beyond the proposed 80% allowance, FLOPs were 5.9% higher, and operands were 7.0% higher. A further reduction to C3's final loss of 3.9532 was never observed for C9 by step 4,400.

With a 400-update observation interval, C9 would qualify at 4,000 and C3 at 2,400, a ratio of 0.696. The 800-update subset leaves both C3 and C9 without a qualifying pair. These are observation-grid checks on the same trajectories.

### What changes at fixed budgets?

- **Training communication.** The 75% mask led at both budgets. C6 scored 3.9264 against C3's 3.9532 at 112.01 GB, subject to the C6 exception. C5 scored 3.8613 against C2's 3.9026 at 224.02 GB. Under operand budgets the same winners remained, with smaller margins. C9 had exhausted its update cap while spending only 76.6% of the smaller modeled budget.
- **Training FLOPs.** The best DiLoCo run led the best combined run by 0.0119, 0.0101 and 0.0144 nats/token at 50%, 75% and 100%. Within H200, C9 led C3 by 0.1991 at half compute and trailed by 0.0560 at full compute. The direction changed with the loss range.
- **Training tokens.** At 157.29M targets, the 75% mask cost 0.061–0.098 additional nats/token against its same-interval reference. The 50% mask cost 0.247–0.362. At 50% coverage the H50 run barely qualified at the last observation, while H100 and H200 qualified earlier. Increasing H did not consistently amplify the deficit.
- **Reconstruction.** At the endpoint, full-model loss minus the mean local slice loss was +0.066 for C7, +0.032 for C8 and −0.014 for C9. The direction changes across H. These disjoint-slice measurements are descriptive and cannot isolate the cause of the optimization gap.

Peak allocated GPU memory was 9.15 GiB for C9 and 16.23 GiB for C3. Their supervised full runs took 918 and 806 seconds across different step caps. These operational measurements do not affect ranking.

### Reading both screens together

The [150M results](../stress_b_150m/) also favor 50% H200 to the original target. From 150M to 400M, modeled savings shrank from 35.6% to 24.8%, extra tokens rose from 40% to 80%, and the operand saving disappeared. At both scales the 75% mask had better full-model loss under the two fixed communication limits. The next tests are paired independent confirmation of the frozen winners and the long-run H400 challenge. The screens alone cannot support a held-out quality or physical-network claim.

## Training costs to the full-model target

The step-1,600 DiLoCo losses were C1 4.040048, C2 4.096970, C3 4.193937 nats/token. Their median plus 0.02 gives the [frozen target](protocol/C-Q.json) of **4.116970**. Qualification requires two consecutive observations at or below the target. Costs include training through the second observation. H counts local updates between synchronizations.

| Arm | Qualifying steps | Loss at second | Training GB | Ratio | Training PFLOPs | Training targets, M |
|---|---:|---:|---:|---:|---:|---:|
| [C1 · DiLoCo H50](runs/C1/) | 1,400–1,600 | 4.0400 | 298.70 | 3.200× | 268.46 | 104.86 |
| [C2 · DiLoCo H100](runs/C2/) | 1,600–1,800 | 4.0316 | 168.02 | 1.800× | 302.02 | 117.96 |
| [C3 · DiLoCo H200](runs/C3/) | 1,800–2,000 | 4.0447 | 93.34 | 1.000× | 335.57 | 131.07 |
| [C4 · Combined 75% H50](runs/C4/) | 1,800–2,000 | 4.0357 | 264.64 | 2.835× | 261.35 | 131.07 |
| [C5 · Combined 75% H100](runs/C5/) | 1,800–2,000 | 4.0574 | 132.32 | 1.418× | 261.34 | 131.07 |
| [C6 · Combined 75% H200](runs/C6/) | 2,000–2,200 | 4.0564 | 72.78 | 0.780× | 287.48 | 144.18 |
| [C7 · Combined 50% H50](runs/C7/) | 4,200–4,400 | 4.1131 | 343.01 | 3.675× | 411.66 | 288.36 |
| [C8 · Combined 50% H100](runs/C8/) | 3,200–3,400 | 4.0829 | 132.53 | 1.420× | 318.10 | 222.82 |
| [C9 · Combined 50% H200](runs/C9/) | 3,400–3,600 | 4.0618 | 70.16 | 0.752× | 336.81 | 235.93 |

Ratios use the cheapest qualifying DiLoCo reference. Selection among combined arms minimizes modeled training bytes, then training FLOPs, training tokens and finally slot ID. The [cost table](to_q.csv) also reapplies the rule to the 400- and 800-step grids as sensitivity checks. Only the available observations change in those checks.

The [additional loss check](reference_loss.csv) compares each combined arm with each DiLoCo reference at the loss actually observed on its second qualifying evaluation. It uses the first single combined observation at least that good and reports the ratios of training costs at those two observations. Empty match fields indicate an unavailable reference or no match by the cap. This post hoc diagnostic leaves selection unchanged.

## Three training budgets

All losses are full-model monitor losses in nats/token. Lower is better. Each cell gives the lowest loss in its family at the last available observation within that budget, with the slot and step. Different rows may favor different configurations.

| Training budget | Best DiLoCo | Best combined |
|---|---|---|
| 201.34 PFLOPs | C1 · 4.2157 at 1,200 | C4 · 4.2276 at 1,400 |
| 302.02 PFLOPs | C1 · 3.9820 at 1,800 | C4 · 3.9921 at 2,200 |
| 402.69 PFLOPs | C1 · 3.8590 at 2,400 | C4 · 3.8734 at 3,000 |
| 112.01 GB | C3 · 3.9532 at 2,400 | C6 · 3.9264 at 3,200 |
| 224.02 GB | C2 · 3.9026 at 2,400 | C5 · 3.8613 at 3,200 |
| 26.21M tokens | C1 · 5.3608 at 400 | C4 · 5.4593 at 400 |
| 52.43M tokens | C1 · 4.6142 at 800 | C4 · 4.7549 at 800 |
| 78.64M tokens | C1 · 4.2157 at 1,200 | C4 · 4.3421 at 1,200 |
| 104.86M tokens | C1 · 4.0400 at 1,600 | C4 · 4.1459 at 1,600 |
| 131.07M tokens | C1 · 3.9328 at 2,000 | C4 · 4.0357 at 2,000 |
| 157.29M tokens | C1 · 3.8590 at 2,400 | C4 · 3.9574 at 2,400 |

The [budget table](budgets.csv) reports the actual consumption and signed difference (actual minus budget) for every arm, including a separate cross-check with training NCCL operand budgets. A step-zero entry means no trained observation fit the budget. A capped run may leave part of a budget unused. There is no interpolation.

### IsoFLOPs

Full compute is DiLoCo H100 through 2,400 updates (402.687462 PFLOPs). The 50%, 75% and 100% comparisons allow 0.001% relative rounding tolerance for training FLOPs only.

![Monitor loss against three training compute budgets by arm](plots/isoflops.png)

### IsoCommunication

Modeled training payload budgets use DiLoCo H100 after 1,200 and 2,400 updates. For each synchronized FP32 tensor with size *s* and *k* holders, the model charges 2(*k*−1)*s* bytes. NCCL training operands count *k* · *s*. Synchronous controls also reduce an FP64 norm scalar. GB are decimal. Physical link traffic is unknown.

![Loss and budget use for two training communication budgets](plots/isocommunication.png)

### IsoTokens

All arms saw the same paired order without cycling. Four ranks each used 16 sequences of length 1,024 per local update for 65,536 global training targets. Every arm used the same learning rate at matched token counts. The rate increased linearly from 0.0000004 at update 1 to 0.0004 at update 1,000 and stayed at 0.0004 thereafter. Only local optimizer updates advanced the schedule. AdamW used betas 0.9 and 0.95 and a gradient clipping norm of 1.0.

![Loss at six matched training token counts](plots/isotokens.png)

## Completed trajectories

All 9 runs continued to their step caps. The [endpoint table](endpoints.csv) covers 350 synchronization rounds. The [run logs](runs/) contain 159 monitor observations.

| Run | Final step | Loss | Training GB | Training operand GB | Training PFLOPs | Training targets, M |
|---|---:|---:|---:|---:|---:|---:|
| C1 · DiLoCo H50 | 2,400 | 3.8590 | 448.05 | 298.70 | 402.69 | 157.29 |
| C2 · DiLoCo H100 | 2,400 | 3.9026 | 224.02 | 149.35 | 402.69 | 157.29 |
| C3 · DiLoCo H200 | 2,400 | 3.9532 | 112.01 | 74.67 | 402.69 | 157.29 |
| C4 · Combined 75% H50 | 3,200 | 3.8534 | 423.43 | 311.28 | 418.15 | 209.72 |
| C5 · Combined 75% H100 | 3,200 | 3.8613 | 211.71 | 155.64 | 418.15 | 209.72 |
| C6 · Combined 75% H200 | 3,200 | 3.9264 | 105.86 | 77.82 | 418.15 | 209.72 |
| C7 · Combined 50% H50 | 4,400 | 4.1131 | 343.01 | 308.41 | 411.66 | 288.36 |
| C8 · Combined 50% H100 | 4,400 | 4.0361 | 171.51 | 154.21 | 411.66 | 288.36 |
| C9 · Combined 50% H200 | 4,400 | 4.0048 | 85.75 | 77.10 | 411.66 | 288.36 |

## Evaluation diagnostics and reproducibility

At step zero and every 200 updates, the full model scored 524,288 monitor targets. For partial models, rank 0 alone received the missing blocks and scored the full validation selection. Each pass transferred 339,775,488 bytes at 75% coverage and 679,550,976 bytes at 50%. The transfer payload counts each send once. The diagnostic operand counter includes both endpoints. Full-coverage workers scored disjoint slices using their existing weights.

Only training targets, training FLOPs and training tensor communication count toward the budgets. The [diagnostic table](diagnostics.csv) records cumulative monitor and subnetwork scoring costs separately, alongside optimizer summaries for the preceding observation window. Reconstruction, evaluation, control traffic, checkpointing, timing and memory never rank methods. The [matrix](protocol/matrix.json) binds costs, source hashes, configs and assignments. The [TensorBoard events](tensorboard/) mirror each run. Verification checks the optimizer configuration and the learning rate recorded at the end of every synchronization round.

From the repository root, verify the tables with Python 3.12 or reproduce the figures with Matplotlib 3.11.2 and NumPy 2.5.5.

```sh
DIR=osp_gpu/reports/stress_c_400m
python -m osp_gpu.scripts.stress_report --stage C --directory "$DIR" --verify
python -m osp_gpu.scripts.stress_report --stage C --directory "$DIR"
tensorboard --logdir "$DIR/tensorboard" --host 127.0.0.1
```

# Phase B · 150M training budgets on English C4 · seed 101

**B9 (Combined 50% H200)** reached the full-model quality target at step 2,800 with **23.36 GB** of modeled training traffic. **B3 (DiLoCo H200)** was the cheapest qualifying DiLoCo reference at 36.28 GB through step 2,000. The combined arm's modeled training traffic was **35.6% lower** (0.644×). This seed meets the proposed 20% saving in modeled training transfer. The threshold corresponds to 29.03 GB. Through qualification, B9's estimated training compute was 18.6% lower and its training token count was 40.0% higher relative to B3. Its training NCCL operand volume was 16.7% lower (20.14 versus 24.19 GB).

This is an exploratory single-seed screen under the [revised plan](../../RESEARCH_PLAN.md). The training-only rule was adopted after earlier screening data were seen. Independent confirmation and held-out quality remain open.

## What the 150M screen establishes

**The cheapest crossing and the strongest learning curve came from different masks.** B9, with six blocks per rank, is the selection under the frozen rule. At a fixed communication budget, nine blocks per rank gave lower loss. The distinction matters when deciding which claim to test on fresh seeds.

- **Comparable quality is the main uncertainty.** B9 first dipped below Q by just 0.0049 at step 2,600. At the second observation B9 scored 4.1940 and B3 scored 4.1280 at its own second observation. Both qualify, yet the gap is 0.0660 nats/token. It is a monitor gap and cannot resolve the paired holdout criterion.
- **Matching B3's observed loss costs more.** In the [post hoc check](reference_loss.csv), B9 first reached 4.1280 or better at 3,600 updates, scoring 4.1138. Its 30.03 GB then saved 17.2% against B3's 36.28 GB, with 80% more tokens, 4.6% more FLOPs and 7.1% more NCCL operands. None of the six combined arms saved 20% at that particular loss on the recorded grid. An unobserved crossing between checkpoints could change the estimate.
- **B6 nearly met the original screen at much closer observed loss.** At H200 and 75% coverage, 2,200 updates cost 29.13 GB and scored 4.1303. This saves 19.7%, missing the proposed cutoff by 0.10 GB. At 43.54 GB, B6 scored 3.9673 against B3's 4.0190. At 87.08 GB, B5 scored 3.9134 against B2's 3.9517. Both combined runs used 3,200 updates to the references' 2,400. The same winners persist under training operand budgets, with smaller margins. Each reached its planned step cap under the modeled budget.
- **The compute advantage weakened as training progressed.** The best combined loss beat the best DiLoCo loss by 0.0619 and 0.0186 at half and three-quarters compute. At full compute, B4 trailed B1 by 0.0039. At H200 alone, B6 beat B3 by 0.0362 while B9 trailed by 0.0714 at the full compute budget. These comparisons use different numbers of updates even with identical schedules by step.
- **Data efficiency remains a cost.** At 157.29M targets, the 75% arms were 0.060–0.088 nats worse than their same-H references. The 50% arms were 0.239–0.305 worse. Even synchronized SDP trailed DDP by 0.346 at this exposure. Reducing depth already carries a penalty at H1. Infrequent synchronization alone cannot explain the pattern. Conversely, B9 beat synchronous SDP's endpoint loss by spending additional updates at a fraction of its communication cost.
- **Measurement cadence matters.** Subsampling to every 400 updates puts B9 at 3,200 and B3 at 2,400, a ratio of 0.613. With 800-update spacing B3 lacks two qualifying observations. The reduced reference set cannot support the primary comparison. Neither subsampling changes the monitored training trajectories or adds validation cost.

For operational context, peak allocated GPU memory was 6.78 GiB for B9 and 11.67 GiB for B3. Their supervised full runs took 413 and 368 seconds, respectively, across different step caps. These are feasibility observations only.

**Next test.** Retain B9 for the specified independent-seed and holdout comparison. If a follow-up is approved, compare B6 separately at a stricter, prospectively fixed target and extend the H200 DiLoCo baseline beyond its current cap. This would test whether B6's communication advantage persists when both arms can spend the available budget. The revised schedule and evaluator changed together, so this screen cannot attribute any change from earlier results to either intervention alone.

## Training costs to the full-model target

The step-1,600 DiLoCo losses were B1 4.121752, B2 4.206129, B3 4.314558 nats/token. Their median plus 0.02 gives the [frozen target](protocol/B-Q.json) of **4.226129**. Qualification requires two consecutive observations at or below the target. Costs include training through the second observation. H counts local updates between synchronizations.

| Arm | Qualifying steps | Loss at second | Training GB | Ratio | Training PFLOPs | Training targets, M |
|---|---:|---:|---:|---:|---:|---:|
| [B1 · DiLoCo H50](runs/B1/) | 1,400–1,600 | 4.1218 | 116.11 | 3.200× | 110.95 | 104.86 |
| [B2 · DiLoCo H100](runs/B2/) | 1,600–1,800 | 4.1207 | 65.31 | 1.800× | 124.82 | 117.96 |
| [B3 · DiLoCo H200](runs/B3/) | 1,800–2,000 | 4.1280 | 36.28 | 1.000× | 138.69 | 131.07 |
| [B4 · Combined 75% H50](runs/B4/) | 1,600–1,800 | 4.1402 | 95.34 | 2.628× | 98.69 | 117.96 |
| [B5 · Combined 75% H100](runs/B5/) | 1,800–2,000 | 4.1301 | 52.97 | 1.460× | 109.65 | 131.07 |
| [B6 · Combined 75% H200](runs/B6/) | 2,000–2,200 | 4.1303 | 29.13 | 0.803× | 120.62 | 144.18 |
| [B7 · Combined 50% H50](runs/B7/) | 2,400–2,600 | 4.1801 | 86.75 | 2.391× | 104.81 | 170.39 |
| [B8 · Combined 50% H100](runs/B8/) | 2,600–2,800 | 4.1826 | 46.71 | 1.287× | 112.87 | 183.50 |
| [B9 · Combined 50% H200](runs/B9/) | 2,600–2,800 | 4.1940 | 23.36 | 0.644× | 112.87 | 183.50 |
| [B10 · DDP](runs/B10/) | 1,400–1,600 | 4.0283 | 5,805.36 | 160.000× | 110.95 | 104.86 |
| [B11 · SDP 50%](runs/B11/) | 2,200–2,400 | 4.1788 | 4,003.72 | 110.345× | 96.75 | 157.29 |

Ratios use the cheapest qualifying DiLoCo reference. Selection among combined arms minimizes modeled training bytes, then training FLOPs, training tokens and finally slot ID. The [cost table](to_q.csv) also reapplies the rule to the 400- and 800-step grids as sensitivity checks. Only the available observations change in those checks.

The [additional loss check](reference_loss.csv) compares each combined arm with each DiLoCo reference at the loss actually observed on its second qualifying evaluation. It uses the first single combined observation at least that good and reports the ratios of training costs at those two observations. Empty match fields indicate an unavailable reference or no match by the cap. This post hoc diagnostic leaves selection unchanged.

## Three training budgets

All losses are full-model monitor losses in nats/token. Lower is better. Each cell gives the lowest loss in its family at the last available observation within that budget, with the slot and step. Different rows may favor different configurations.

| Training budget | Best DiLoCo | Best combined | DDP | SDP 50% |
|---|---|---|---|---|
| 83.21 PFLOPs | B1 · 4.3719 at 1,200 | B7 · 4.3100 at 2,000 | B10 · 4.4241 at 1,000 | B11 · 4.2648 at 2,000 |
| 124.82 PFLOPs | B1 · 4.0486 at 1,800 | B4 · 4.0300 at 2,200 | B10 · 4.0283 at 1,600 | B11 · 4.1788 at 2,400 |
| 166.42 PFLOPs | B1 · 3.9078 at 2,400 | B4 · 3.9117 at 3,000 | B10 · 3.8690 at 2,200 | B11 · 4.1788 at 2,400 |
| 43.54 GB | B3 · 4.0190 at 2,400 | B6 · 3.9673 at 3,200 | B10 · 10.5640 at 0 | B11 · 10.5640 at 0 |
| 87.08 GB | B2 · 3.9517 at 2,400 | B5 · 3.9134 at 3,200 | B10 · 10.5640 at 0 | B11 · 10.5640 at 0 |
| 26.21M tokens | B1 · 5.5551 at 400 | B4 · 5.6254 at 400 | B10 · 5.4203 at 400 | B11 · 5.7687 at 400 |
| 52.43M tokens | B1 · 4.8294 at 800 | B4 · 4.9200 at 800 | B10 · 4.6703 at 800 | B11 · 5.0834 at 800 |
| 78.64M tokens | B1 · 4.3719 at 1,200 | B4 · 4.4686 at 1,200 | B10 · 4.2371 at 1,200 | B11 · 4.6507 at 1,200 |
| 104.86M tokens | B1 · 4.1218 at 1,600 | B4 · 4.2143 at 1,600 | B10 · 4.0283 at 1,600 | B11 · 4.3949 at 1,600 |
| 131.07M tokens | B1 · 3.9873 at 2,000 | B4 · 4.0788 at 2,000 | B10 · 3.9097 at 2,000 | B11 · 4.2648 at 2,000 |
| 157.29M tokens | B1 · 3.9078 at 2,400 | B4 · 3.9962 at 2,400 | B10 · 3.8331 at 2,400 | B11 · 4.1788 at 2,400 |

The [budget table](budgets.csv) reports the actual consumption and signed difference (actual minus budget) for every arm, including a separate cross-check with training NCCL operand budgets. A step-zero entry means no trained observation fit the budget. A capped run may leave part of a budget unused. There is no interpolation.

### IsoFLOPs

Full compute is DiLoCo H100 through 2,400 updates (166.424118 PFLOPs). The 50%, 75% and 100% comparisons allow 0.001% relative rounding tolerance for training FLOPs only.

![Monitor loss against three training compute budgets by arm](plots/isoflops.png)

### IsoCommunication

Modeled training payload budgets use DiLoCo H100 after 1,200 and 2,400 updates. For each synchronized FP32 tensor with size *s* and *k* holders, the model charges 2(*k*−1)*s* bytes. NCCL training operands count *k* · *s*. Synchronous controls also reduce an FP64 norm scalar. GB are decimal. Physical link traffic is unknown.

![Loss and budget use for two training communication budgets](plots/isocommunication.png)

### IsoTokens

All arms saw the same paired order without cycling. Four ranks each used 16 sequences of length 1,024 per local update for 65,536 global training targets. Every arm used the same learning rate at matched token counts. The rate increased linearly from 0.0000004 at update 1 to 0.0004 at update 1,000 and stayed at 0.0004 thereafter. Only local optimizer updates advanced the schedule. AdamW used betas 0.9 and 0.95 and a gradient clipping norm of 1.0.

![Loss at six matched training token counts](plots/isotokens.png)

## Completed trajectories

All 11 runs continued to their step caps. The [endpoint table](endpoints.csv) covers 5,143 synchronization rounds. The [run logs](runs/) contain 182 monitor observations.

| Run | Final step | Loss | Training GB | Training operand GB | Training PFLOPs | Training targets, M |
|---|---:|---:|---:|---:|---:|---:|
| B1 · DiLoCo H50 | 2,400 | 3.9078 | 174.16 | 116.11 | 166.42 | 157.29 |
| B2 · DiLoCo H100 | 2,400 | 3.9517 | 87.08 | 58.05 | 166.42 | 157.29 |
| B3 · DiLoCo H200 | 2,400 | 4.0190 | 43.54 | 29.03 | 166.42 | 157.29 |
| B4 · Combined 75% H50 | 3,200 | 3.8945 | 169.49 | 123.45 | 175.45 | 209.72 |
| B5 · Combined 75% H100 | 3,200 | 3.9134 | 84.75 | 61.72 | 175.45 | 209.72 |
| B6 · Combined 75% H200 | 3,200 | 3.9673 | 42.37 | 30.86 | 175.44 | 209.72 |
| B7 · Combined 50% H50 | 4,200 | 4.0409 | 140.13 | 120.86 | 169.30 | 275.25 |
| B8 · Combined 50% H100 | 4,200 | 4.0795 | 70.07 | 60.43 | 169.30 | 275.25 |
| B9 · Combined 50% H200 | 4,200 | 4.0776 | 35.03 | 30.22 | 169.30 | 275.25 |
| B10 · DDP | 2,400 | 3.8331 | 8,708.04 | 5,805.36 | 166.43 | 157.29 |
| B11 · SDP 50% | 2,400 | 4.1788 | 4,003.72 | 3,453.20 | 96.75 | 157.29 |

## Evaluation diagnostics and reproducibility

At step zero and every 200 updates, the full model scored 524,288 monitor targets. For partial models, rank 0 alone received the missing blocks and scored the full validation selection. Each pass transferred 122,508,288 bytes at 75% coverage and 245,016,576 bytes at 50%. The transfer payload counts each send once. The diagnostic operand counter includes both endpoints. Full-coverage workers scored disjoint slices using their existing weights.

Only training targets, training FLOPs and training tensor communication count toward the budgets. The [diagnostic table](diagnostics.csv) records cumulative monitor and subnetwork scoring costs separately, alongside optimizer summaries for the preceding observation window. Reconstruction, evaluation, control traffic, checkpointing, timing and memory never rank methods. The [matrix](protocol/matrix.json) binds costs, source hashes, configs and assignments. The [TensorBoard events](tensorboard/) mirror each run. Verification checks the optimizer configuration and the learning rate recorded at the end of every synchronization round.

From the repository root, verify the tables with Python 3.12 or reproduce the figures with Matplotlib 3.11.2 and NumPy 2.5.5.

```sh
DIR=osp_gpu/reports/stress_b_150m
python -m osp_gpu.scripts.stress_report --stage B --directory "$DIR" --verify
python -m osp_gpu.scripts.stress_report --stage B --directory "$DIR"
tensorboard --logdir "$DIR/tensorboard" --host 127.0.0.1
```

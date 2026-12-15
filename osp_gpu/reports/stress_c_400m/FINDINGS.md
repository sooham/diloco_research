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

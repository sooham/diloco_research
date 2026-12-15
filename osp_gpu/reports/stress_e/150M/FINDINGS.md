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

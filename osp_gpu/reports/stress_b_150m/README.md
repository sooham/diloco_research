# Stage B · Can overlapping subnetworks beat a longer DiLoCo interval?

**Ordinary DiLoCo H200 used the least communication to reach the validation target on this seed.** The cheapest combined arm was **B6** (75% coverage, H200). It used **46.77 GB**, 28.9% more than **36.28 GB** for ordinary DiLoCo H200 (B3). The proposed 20% saving would require at most **29.03 GB**. Both reached comparable assembled-model monitor loss. This comparison covers one screening seed on the 150M architecture. It does not establish held-out quality or generalization.

All 11 runs reached their step caps. The three DiLoCo references and all six combined arms reached the quality target. The predetermined ranking selects B6 for any later confirmation. No confirmation or holdout evaluation was performed.

## 1 · IsoValidationLoss

The [frozen target](protocol/B-Q.json) was published [before B4](https://github.com/sooham/diloco_research/commit/17a3f361273e7e7c778c19814ea80a020223ee8f). At step 1,600, the D50, D100 and D200 full-model losses were 4.122014, 4.205966 and 4.315680 nats/token. Their median plus 0.02 gives **Q = 4.225966**. We charged through the second consecutive scheduled evaluation at or below Q. Screening continued to each cap.

![Modeled GB through the second qualifying observation with training and monitoring costs separated](plots/isovalidation_loss.png)

| Arm | First qualifying pair | Loss at second | Training GB | Monitor GB | Total GB | vs B3 | Training PFLOPs | Targets, M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B1 · DiLoCo H50 | 1,400–1,600 | 4.1220 | 116.11 | 0.00 | 116.11 | 3.200× | 110.95 | 104.86 |
| B2 · DiLoCo H100 | 1,600–1,800 | 4.1215 | 65.31 | 0.00 | 65.31 | 1.800× | 124.82 | 117.96 |
| B3 · DiLoCo H200 | 1,800–2,000 | 4.1286 | 36.28 | 0.00 | 36.28 | 1.000× | 138.69 | 131.07 |
| B4 · 75% H50 | 1,800–2,000 | 4.0930 | 105.93 | 16.17 | 122.10 | 3.365× | 109.65 | 131.07 |
| B5 · 75% H100 | 1,800–2,000 | 4.1475 | 52.97 | 16.17 | 69.14 | 1.905× | 109.65 | 131.07 |
| B6 · 75% H200 | 2,000–2,200 | 4.1406 | 29.13 | 17.64 | 46.77 | 1.289× | 120.62 | 144.18 |
| B7 · 50% H50 | 2,400–2,600 | 4.1823 | 86.75 | 20.58 | 107.33 | 2.958× | 104.81 | 170.39 |
| B8 · 50% H100 | 2,600–2,800 | 4.1840 | 46.71 | 22.05 | 68.76 | 1.895× | 112.87 | 183.50 |
| B9 · 50% H200 | 2,800–3,000 | 4.1864 | 25.02 | 23.52 | 48.55 | 1.338× | 120.93 | 196.61 |
| B10 · DDP | 1,400–1,600 | 4.0271 | 5,805.36 | 0.00 | 5,805.38 | 159.999× | 110.95 | 104.86 |
| B11 · SDP 50% | Miss at cap | — | — | — | — | — | — | — |

Here and below, 75% and 50% with H denote combined training. H counts local updates between synchronizations. The [exact costs](to_q.csv) include measured socket frames in the total. In particular, **B6 saved 7.15 GB on training but spent 17.64 GB on reconstruction.** Each of its 12 monitor passes through step 2,200, including the initial pass, added 1.4701 GB. B3 already had the full model on every worker. B9 (50%, H200) cut training traffic by 31.0% relative to B3, then spent 23.52 GB on its 16 reconstructions. Its total exceeded B3 by 33.8%.

B6 used **13.0% fewer training FLOPs**, **20.9% less peak allocated memory** and **10% more tokens** than B3 through Q. B3 had slightly lower loss at qualification (4.1286 against 4.1406). H200 beat every combined configuration on total cost to Q, but B6 retained a compute advantage. Comparing only to DiLoCo H100 would suggest a 28.4% saving for B6. Including H200 reverses the conclusion.

### How much does the monitoring frequency matter?

| Monitor interval | Cheapest qualifying DiLoCo | Cheapest qualifying combined | Ratio | Interpretation |
|---|---|---|---:|---|
| 200, observed | B3, 36.28 GB | B6, 46.77 GB | 1.289 | 28.9% more |
| 400, modeled | B3, 43.54 GB | B9, 39.92 GB | 0.917 | 8.3% less, below the proposed saving |
| 800, modeled | B2, 87.08 GB among B1 and B2 | B9, 42.19 GB | — | Incomplete reference set |

The [sensitivity analysis](to_q.csv) subsamples the actual observations and reapplies the two-observation rule. It removes omitted reconstruction payload and identifiable evaluation frames while retaining other control traffic. B3 has only one qualifying observation on the 800-step grid before its cap. The 400-step grid would change the cheapest combined arm. Neither counterfactual changes the primary choice.

## 2 · IsoFLOPs

![Full-model monitor loss at half, three quarters and all of the DiLoCo H100 compute budget](plots/isoflops.png)

The 2,400-step D100 budget was **166.4241 PFLOPs** using the actual catalog and runtime estimator. We took the last recorded observation within 50%, 75% and 100% of this budget, allowing a relative rounding tolerance of 0.00001. [Exact amounts, differences and selected observations](budgets.csv) retain any underspend. No losses were interpolated.

| Budget | Best DiLoCo | Best combined | DDP | SDP 50% |
|---|---|---|---|---|
| 50% · 83.21 PFLOPs | B1 · 4.3713 at 1,200 | B7 · 4.3514 at 2,000 | B10 · 4.4217 at 1,000 | B11 · 4.3714 at 2,000 |
| 75% · 124.82 PFLOPs | B1 · 4.0481 at 1,800 | B4 · 4.0390 at 2,200 | B10 · 4.0271 at 1,600 | B11 · 4.2522 at 2,400 |
| 100% · 166.42 PFLOPs | B1 · 3.9056 at 2,400 | B4 · 3.9144 at 3,000 | B10 · 3.8648 at 2,200 | B11 · 4.2522 at 2,400 |

At the full budget B4 (75%, H50) came within 0.0088 nats/token of B1 (H50). B4 used 3,000 updates and B1 used 2,400. The three 50% configurations used 4,000 updates each and still trailed the best DiLoCo by at least 0.138 nats/token. At the two smaller budgets the best combined arm had a small numerical edge over the best DiLoCo. One seed cannot establish that these differences are reproducible.

DDP's 2,400-step estimate exceeded the full budget by 0.00167%, above the allowed 0.001%. The grid therefore uses its 2,200-step loss. SDP exhausted its step cap at 96.75 PFLOPs, so the same final observation appears in both larger budgets.

## 3 · IsoCommunication

![Loss and step reached under two training-only and two total communication budgets](plots/isocommunication.png)

| D100 budget | Best DiLoCo loss | Best combined loss | Lower loss |
|---|---|---|---|
| 1,200 steps, training only | B3 · 4.0180 | B6 · 3.9669 | Combined |
| 2,400 steps, training only | B2 · 3.9521 | B5 · 3.9134 | Combined |
| 1,200 steps, total | B3 · 4.0665 | B6 · 4.2075 | DiLoCo |
| 2,400 steps, total | B2 · 3.9521 | B6 · 3.9669 | DiLoCo |

**Counting monitoring changes the winner at both budgets.** The smaller total budget is particularly sensitive to the evaluation grid. B3's final observation exceeded it by only 244,768 bytes after terminal coordination, so the strict rule uses step 2,200. Even B3's excluded step-2,400 loss would leave the same ranking. B6 and B9 sometimes finish below the budget because their trajectories end. Both synchronous controls can afford only step zero under these budgets. Their first scheduled trained observation requires 200 synchronizations.

The [budget table](budgets.csv) also compares NCCL operand bytes separately. At Q, B6 submitted 44.74 GB of NCCL operands plus socket frames against 24.19 GB for B3. These are different accounting measures from the modeled payload in the figure. Neither measures physical PCIe traffic.

## 4 · IsoTokens

![Loss at equal target-token counts by synchronization interval and synchronous controls](plots/isotokens.png)

At all six matched token counts every combined arm had higher loss than DiLoCo at the same H. After 2,400 steps (157.29 million targets), the 75% penalty was **0.097, 0.087 and 0.071** nats/token for H50, H100 and H200. The 50% penalties were **0.320, 0.321 and 0.291**. Longer H increased absolute endpoint losses across the three coverages, with no consistent amplification of the coverage penalty.

Additional updates closed some gaps. At 3,200 steps, the three 75% runs beat the corresponding 2,400-step DiLoCo losses. Even after 4,200 steps, the 50% arms trailed their corresponding DiLoCo endpoints. Equal token counts imply different learning rates during warmup because the schedule follows cumulative training compute.

**The synchronous controls help separate coverage from synchronization.** DDP had the lowest 2,400-step loss (3.8310) and used 5.81 TB to reach Q. Synchronous 50% SDP ended at 4.2522, missing Q by 0.0263. At the same 2,400 steps and nearly identical training compute, B7 (50%, H50) achieved 4.2255 with 99.19 GB against SDP's 4,022.86 GB. It needed a further 200 updates for the second qualifying observation. B8 and B9 had higher losses than SDP at 2,400 steps and qualified later. The synchronous SDP control had no budget beyond 2,400 steps, so its miss does not show that it could never reach Q.

The [diagnostics](diagnostics.csv) show that at step 2,400 all six assembled combined models had lower loss than their own subnetworks averaged over disjoint monitor slices. For B6 the difference was 0.233 nats/token in favor of the full model. The assembled models still trailed full-coverage DiLoCo at matched tokens. This pattern points to a data-efficiency cost. Reconstruction also adds communication.

At equal synchronization counts, B3 had the lowest loss among B1–B9 at 4, 8 and 12 rounds. These comparisons give H200 more training tokens. B8 and B1 performed approximately 4.031 and 3.467 PFLOPs per round, a 16.3% difference. At 12 rounds, B8 reached 4.9118 after 1,200 steps and B1 reached 5.1219 after 600. B8 had twice the token exposure.

## Execution and resource use

The four GPUs ran one arm at a time for 83.9 supervised minutes out of 198 allocated. The first launch through the last completion spanned 85.8 minutes including checks and publishing between runs. The longest allocation was 13.2 minutes under an 18-minute cap. We verified 5,143 round records and 182 full-model observations. All 11 arms completed on the first attempt between **2026-12-14 23:13:56 UTC** and **2026-12-15 00:39:47 UTC**. Together they consumed 2.241 billion training targets, including repeated exposure across paired runs.

| Run and logs | Final step | Loss | Train PFLOPs | Targets, M | Allocated / reserved GiB | Seconds |
|---|---:|---:|---:|---:|---:|---:|
| [B1 · DiLoCo H50](runs/B1/) | 2,400 | 3.9056 | 166.42 | 157.29 | 11.67 / 13.29 | 380.6 |
| [B2 · DiLoCo H100](runs/B2/) | 2,400 | 3.9521 | 166.42 | 157.29 | 11.67 / 13.29 | 376.1 |
| [B3 · DiLoCo H200](runs/B3/) | 2,400 | 4.0180 | 166.42 | 157.29 | 11.67 / 13.29 | 373.2 |
| [B4 · 75% H50](runs/B4/) | 3,200 | 3.8953 | 175.45 | 209.72 | 9.22 / 9.88 | 411.3 |
| [B5 · 75% H100](runs/B5/) | 3,200 | 3.9134 | 175.45 | 209.72 | 9.22 / 9.88 | 404.1 |
| [B6 · 75% H200](runs/B6/) | 3,200 | 3.9669 | 175.44 | 209.72 | 9.22 / 9.88 | 398.0 |
| [B7 · 50% H50](runs/B7/) | 4,200 | 4.0337 | 169.30 | 275.25 | 6.77 / 7.61 | 399.8 |
| [B8 · 50% H100](runs/B8/) | 4,200 | 4.0529 | 169.30 | 275.25 | 6.77 / 7.61 | 388.8 |
| [B9 · 50% H200](runs/B9/) | 4,200 | 4.0696 | 169.30 | 275.25 | 6.77 / 7.61 | 383.2 |
| [B10 · DDP](runs/B10/) | 2,400 | 3.8310 | 166.43 | 157.29 | 10.84 / 11.53 | 707.9 |
| [B11 · SDP 50%](runs/B11/) | 2,400 | 4.2522 | 96.75 | 157.29 | 6.10 / 6.93 | 792.0 |

Peak allocated and reserved memory are the largest per-worker CUDA peaks. Seconds cover the run and data verification. The [endpoint table](endpoints.csv) also includes whole-device samples, steady training speed, collective calls, separate evaluation and diagnostic FLOPs, and the allocation clock. Durations document resource use only. Concurrent preparation of the larger C4 corpus could affect host timing.

## Scope and reproducibility

- **Model and training.** Four RTX 5090s, one host, seed 101, NCCL, BF16 Flash attention with FP32 weights and optimizer state. The [actual catalog](../../diloco.json) uses 151,181,184 unique parameters, 12 blocks, width 896, 16 heads of size 64, RoPE, tied vocabulary weights and SwiGLU. The [run configs](runs/B1/report.json) record exact model shapes. The generated [matrix](protocol/matrix.json) records costs, masks, overlap and source hashes. Workers hold 12, 9 or 6 blocks with 4, 3 or 2 replicas per block. The original plan's approximate counts and compute budgets differ from this catalog.
- **Training regime.** A batch of 16 sequences per GPU at length 1,024 gives 65,536 training targets per global step. The earlier setting used 512 sequences per GPU, so the optimization regime differs. AdamW peaks at 0.0004. DiLoCo and combined use outer Nesterov with learning rate 0.7 and momentum 0.9. The 1,000-step warmup and 88,000-step cosine horizon use D100-equivalent compute. See the [protocol](../../STRESS.md) and [per-run specifications](protocol/).
- **Data.** The [manifest](protocol/manifest.json) identifies the pinned English C4 revision and tokenizer. The same two prepared training shards provided 359,530,496 usable targets, with the same paired sample order and no cycling. The assembled model scored 512 monitor segments (524,288 targets) at step zero and every 200 updates. No tuning or holdout scores enter the analysis.
- **Accounting.** All GB are decimal. For each FP32 tensor of size *s* with *k* holders, training costs 2(*k*−1)*s* per sync. The synchronous controls also reduce one FP64 norm scalar. Each partial tensor adds 3*s* per full-group monitor broadcast. We add measured framed socket traffic through the observation, including terminal checkpoint coordination only when the final point is used. Process bootstrap, DDP startup broadcasts, transport internals and teardown outside those counters remain unmeasured. Hardware link bytes are unknown.
- **Evidence.** The [launcher](../../scripts/stage_b_arm.py) ran one ordered slot through the frozen study controller at a time with native TensorBoard enabled. The training checkout stayed at base revision `d819ad2` with the working tree bound by the matrix hashes. The [publication branch](https://github.com/sooham/diloco_research/tree/research/stage-b-150m-seed101) includes the actual sources. The [exporter](../../scripts/stage_b_evidence.py) checked the checkpoint files and matched TensorBoard loss and round records to the raw logs before each push. Device UUIDs in telemetry and attempt records were replaced by stable indices. Corpus files and checkpoint tensors remain on the study host.
- **Files.** Each [run directory](runs/) contains `rounds.jsonl` (the training log), `monitor.csv`, `report.json`, the exact config, ledger, attempt, telemetry, checkpoint manifest and console capture. [Diagnostics](diagnostics.csv) summarize each preceding 200-update window and compare the assembled loss against the mean of the four subnetwork slice losses. The [costs to Q](to_q.csv) include the two offline sensitivities. In [budgets.csv](budgets.csv), `difference` is actual minus budget in the named metric's units, and `index` counts budgets from zero.

### Recreate the report figures and inspect TensorBoard

From this directory in the archived branch, use Python 3.12. The tables use only the standard library. Figures were rendered with Matplotlib 3.11.2 and NumPy 2.5.5 in a separate environment. TensorBoard reads the original event payloads under B1 through B11.

```sh
sha256sum --check SHA256SUMS
python analyze.py
python plots.py
tensorboard --logdir tensorboard --host 127.0.0.1
```

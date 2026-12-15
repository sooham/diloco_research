# Research plan · Training communication for DiLoCo with overlapping subnetworks

**Revised 15 December 2026 · Four RTX 5090 GPUs · English C4**

## Question and amendment

Does training on fixed overlapping subnetworks reduce the training communication needed to reach comparable **full-model quality** by at least 20% relative to the cheapest tested full-model DiLoCo interval? Can a longer interval alone explain the gain?

This amendment follows inspection of earlier seed-101 results. Replacement runs remain exploratory. Keep this distinction when interpreting them. Use the revised [protocol](configs/stress/protocol.json), [estimator](metrics.py) and [stage runbook](STRESS.md) together.

The three budget comparisons use only training FLOPs, training communication and training targets. Full-model validation loss measures quality. The validation workload, diagnostic passes, reconstruction, initialization, socket control frames, checkpoint traffic and holdout work never count toward a budget or determine a winner. Record durations and memory for engineering feasibility. A runtime cap can interrupt a run and leave evidence incomplete.

## Fixed design

Use one four-rank NCCL job at a time. Use the [catalog](diloco.json), 12 blocks, RoPE, RMSNorm, bias-free SwiGLU, tied input/output weights, 32,000 tokens and length 1,024. The 150M model has width 896 with 16 heads of size 64. The 400M model has width 1,536 with 12 heads of size 128. Full counts are 151,181,184 and 388,929,024 unique parameters. No learned positional matrix is present.

| Coverage | Blocks per rank | Holders per block | Shared blocks per pair |
|---|---:|---:|---:|
| 100% | 12 | 4 | 12 |
| 75% | 9 | 3 | 6 |
| 50% | 6 | 2 | 2 |

Keep the balanced masks fixed across intervals, seeds and matched controls. Each embedding and the final norm are shared globally. Exclude the disjoint 25% regime.

Use the pinned English C4 and SentencePiece identities, train shards 00000 and 00001, identical paired ordering and no cycling. Shuffle blocks of 65,536 segments and their internal order with the run seed. Verify at least 281,600 segments of 1,025 IDs for 288,358,400 targets plus packing overhead. Keep separately bounded monitor, tune and holdout selections. The monitor uses 512 segments or 524,288 targets per observation. Reserve tuning and holdout data.

Train with 16 sequences per GPU instead of the older 512-sequence regime. Microbatches are 16 for 150M and 8 for 400M. Use BF16 Flash attention, FP32 parameters, state and synchronization, compiled features and fused cross-entropy. AdamW uses peak 0.0004, betas 0.9 and 0.95, epsilon 1e-8, matrix decay 0.1, vector decay 0 and global clip 1.0 within each optimizer. DiLoCo and combined apply outer Nesterov with rate 0.7 and momentum 0.9. DDP and synchronous SDP average gradients before clipping.

Use the same local-update schedule in every arm, including the synchronous controls. For update u starting at 1, the learning rate is 0.0004 × min(u/1,000, 1). Linear warmup starts at 0.0000004 and reaches 0.0004 on update 1,000. Hold that rate thereafter. Disable cosine decay and FLOP normalization. At equal tokens all arms now have identical learning rates. At equal FLOPs a cheaper step can move an arm through warmup sooner. Regenerate both calibration targets from the replacement DiLoCo runs and exclude all earlier trajectories from these analyses.

## Revised training costs

The existing training FLOP formula already excluded evaluation. The numbers below use the resolved shapes and small batch, replacing the earlier approximate plan. Aggregate across all four ranks. GB means 10⁹ bytes. The first six rows list H100 compute. Exact costs at H50 and H200 include their own aggregation frequency.

| Model | Method | Parameters per GPU | TFLOPs/step | NCCL training operand GB/sync | Modeled training GB/sync |
|---|---|---:|---:|---:|---:|
| 150M | DiLoCo | 151,181,184 | 69.3434 | 2.418899 | 3.628348 |
| 150M | Combined 75% | 120,554,112 | 54.8266 | 1.928866 | 2.648282 |
| 150M | Combined 50% | 89,927,040 | 40.3098 | 1.438833 | 1.668216 |
| 400M | DiLoCo | 388,929,024 | 167.7864 | 6.222864 | 9.334297 |
| 400M | Combined 75% | 303,985,152 | 130.6725 | 4.863762 | 6.616093 |
| 400M | Combined 50% | 219,041,280 | 93.5585 | 3.504661 | 3.897889 |
| 150M | DDP H1 | 151,181,184 | 69.3445 | 2.418899 | 3.628348 |
| 150M | SDP 50% H1 | 89,927,040 | 40.3107 | 1.438833 | 1.668216 |

For S local updates and interval H there are floor(S/H) completed synchronizations. Count 65,536 training targets per step. For each synchronized FP32 tensor of size s with k holders, model 2(k−1)s bytes per synchronization. The separate training operand count is k·s. The synchronous controls also reduce one FP64 norm scalar, adding 48 modeled bytes and 32 operand bytes per sync. Report both measurements separately. Neither establishes physical link traffic.

The training estimator counts each active forward path three times for forward and backward, includes dense attention and the tied output matmul, adds the AdamW allowance per step and the aggregation allowance per completed sync. Use the integer cumulative estimator at observations. Validation never advances the LR, step, token, FLOP or training byte counters.

| Model and coverage | PFLOPs per H50 | H100 | H200 | Training operands at equal compute, H100 | Modeled payload at equal compute, H100 |
|---|---:|---:|---:|---:|---:|
| 150M 100% | 3.467 | 6.934 | 13.869 | 100% | 100% |
| 150M 75% | 2.741 | 5.483 | 10.965 | 100.9% | 92.3% |
| 150M 50% | 2.015 | 4.031 | 8.062 | 102.3% | 79.1% |
| 400M 100% | 8.389 | 16.779 | 33.557 | 100% | 100% |
| 400M 75% | 6.534 | 13.067 | 26.134 | 100.4% | 91.0% |
| 400M 50% | 4.678 | 9.356 | 18.712 | 101.0% | 74.9% |

The percentages are continuous approximations relative to the corresponding DiLoCo model. Actual comparisons use recorded points. Smaller groups may reduce modeled transfer even when more operands are submitted at the same training compute.

## Full-model evaluation as a separate diagnostic

At step zero and every 200 updates, pause after release. Full-model replicas score disjoint monitor slices without moving weights. For partial SDP and combined, rank 0 builds one temporary full-depth model, copies its local synchronized parameters, and receives each missing FP32 tensor once from a designated holder. It scores all 512 segments with evaluation microbatch four, discards the temporary model, and resumes with its original subnetwork. The other workers retain their partial models. Record the optional subnetwork slice scores separately.

| Model | Coverage | Missing blocks on rank 0 | Payload per observation | Send + receive operands |
|---|---|---:|---:|---:|
| 150M | 75% | 3 | 122,508,288 B | 245,016,576 B |
| 150M | 50% | 6 | 245,016,576 B | 490,033,152 B |
| 400M | 75% | 3 | 339,775,488 B | 679,550,976 B |
| 400M | 50% | 6 | 679,550,976 B | 1,359,101,952 B |

At 50%, 24 block copies were missing across four partial workers. A full-group broadcast of 12 blocks modeled 36 transfers because some recipients already held a block. A single evaluator needs only six. Count both send and receive submissions but count the transferred payload once. Record evaluation and diagnostic tokens, FLOPs, traffic and duration independently, including step zero.

## Stages and sequencing

**A · Correctness.** Use seed 17. Verify NCCL holder means, exact interrupted/resumed state, D50 versus combined full coverage at H50, reconstruction against a separate assembly, rank-0 routing, preservation of training state and full counter reconciliation. Run eight short probes, D and both partial coverages at H4 on each size plus 150M DDP and SDP. Require finite training, sufficient memory and storage, and projected feasibility before research runs.

**B and C · Screening.** Seed 101. Use the same ordered intervals for both sizes. Run all three references and freeze the architecture's own target before any combined runs. Continue to each cap even after attaining the target. A negative B finding does not veto C.

| Slots | Method | H in order | Steps, 150M / 400M | Rounds, 150M / 400M |
|---|---|---|---|---|
| B1–3, C1–3 | DiLoCo | 50, 100, 200 | 2,400 / 2,400 | 48, 24, 12 for both |
| B4–6, C4–6 | Combined 75% | 50, 100, 200 | 3,200 / 3,200 | 64, 32, 16 for both |
| B7–9, C7–9 | Combined 50% | 50, 100, 200 | 4,200 / 4,400 | 84, 42, 21 / 88, 44, 22 |
| B10, B11 | DDP, SDP 50% | 1 | 2,400 / — | 2,400 / — |

For each model, Q is the median of the three step-1,600 reference monitor losses plus 0.02 nats per target token. Attainment requires two consecutive scheduled monitor losses at or below Q. Charge training through the second observation. Compare to the minimum **training** bytes through Q among D50, D100 and D200. Report incomplete references and never impute a crossing. The 400- and 800-step subsamplings change which observations can qualify, with no change to the training cost formula.

### Three budget comparisons

1. **IsoFLOPs.** Take 50%, 75% and 100% of D100's 2,400-step training FLOPs, 166.424118 PFLOPs for 150M or 402.687462 for 400M. Approximate H100 equivalent steps are 3,035 and 4,129 for 150M at 75% and 50%, or 3,082 and 4,304 for 400M. Allow relative rounding tolerance 0.00001 only for FLOPs.
2. **IsoCommunication.** Compare against D100's 1,200- and 2,400-step training payloads, 43.540181 and 87.080362 GB for 150M or 112.011559 and 224.023118 GB for 400M. Cross-check with separate training operand budgets. No evaluation or control bytes enter either series.
3. **IsoTokens.** Compare at 400, 800, 1,200, 1,600, 2,000 and 2,400 steps, or 26.2144 through 157.2864 million training targets in equal increments.

Use the latest real full-model observation inside each budget. Record actual consumption, mismatch, any step cap and step-zero-only comparisons. No interpolation. Report training cost through Q in a table as a quality safeguard and selection rule. Timing stays operational.

**D · Independent confirmation if authorized.** For each architecture, freeze one eligible combined arm by minimum training bytes to Q, then training FLOPs, training tokens and slot ID. With no eligible arm, report a negative screen. Run all three references and the chosen arm with fresh seeds 202, 303 and 404, in the recorded randomized order per model and seed. Stop at the second qualifying observation or the existing caps. Evaluate up to 24 selected confirmation endpoints once on holdout. Never select from holdout.

Require all paired training-byte ratios below 1 and their median at most 0.80 against the cheapest eligible reference per seed. Require median training FLOP ratio at most 1.10 and training token ratio at most 1.80. Check paired holdout differences against every reference. Require the mean plus 1.8856 times sample SD divided by √3 to be at most 0.02 nats/token and no single difference above 0.04. Three seeds give limited precision. Wide uncertainty can leave the claim inconclusive.

Report H200 dominance separately. A pass on both sizes supports longer evaluation. A pass on only one calls for a scale-specific investigation. Two complete failures support deprioritizing this fixed-mask design. Missing evidence restricts conclusions to completed comparisons. A timeout, interrupted run or broken collective is an infrastructure outcome.

## Execution limits and evidence

Retain the original 22 h 39 min deadline including gaps. The allocations are 45 minutes for preparation, 45 for A, 198 for B, 315 for C, 216 and 420 for the two confirmations, 96 for holdout and 24 for export. Each B run has at most 18 minutes and each C run at most 35. The authorized protocol replacement overwrites A–C outputs in place while retaining consumed phase time and the absolute deadline. A fresh confirmation or holdout is outside this replacement.

Keep the resolved configs and hashes, assignment matrices, tokenizer and data identities, source hashes, hardware and versions, attempt reasons, telemetry, checkpoint manifests, training rounds, full-model observations and TensorBoard events. Separate evaluation work from training in all exported comparisons. See [STRESS.md](STRESS.md) for commands.

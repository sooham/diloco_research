# Research plan · Training communication for DiLoCo with overlapping subnetworks

**Revised 15 December 2026 · Four RTX 5090 GPUs · English C4**

## Question and amendment

Does training on fixed overlapping subnetworks reduce the training communication needed to reach comparable **full-model quality** by at least 20% relative to the cheapest tested full-model DiLoCo interval? Can a longer interval alone explain the gain?

This amendment follows inspection of earlier seed-101 results. Replacement runs remain exploratory. Keep this distinction when interpreting them. This file covers Stages A–E. The [current protocol](configs/stress/protocol.json) and [runbook](STRESS.md) implement A–D. [Stage E](#stage-e) describes the proposed 10,000-update extension. For the exact plan hashed into the original A–D matrix, use [the frozen revision](https://github.com/sooham/diloco_research/blob/a6d9b60675beb16807cde1300a1c1fb0273920cb/osp_gpu/RESEARCH_PLAN.md).

All comparisons count training costs only. B and C compare fixed training FLOPs, communication and token budgets. E compares training costs at fixed validation loss and full-model quality at fixed training FLOPs and communication. Full-model validation loss measures quality. The validation workload, diagnostic passes, reconstruction, initialization, socket control frames, checkpoint traffic and holdout work never count toward a budget or determine a winner. Record durations and memory for engineering feasibility. A runtime cap can interrupt a run and leave evidence incomplete.

## Fixed design

Use one four-rank NCCL job at a time. Use the [catalog](diloco.json), 12 blocks, RoPE, RMSNorm, bias-free SwiGLU, tied input/output weights, 32,000 tokens and length 1,024. The 150M model has width 896 with 16 heads of size 64. The 400M model has width 1,536 with 12 heads of size 128. Full counts are 151,181,184 and 388,929,024 unique parameters. No learned positional matrix is present.

| Coverage | Blocks per rank | Holders per block | Shared blocks per pair |
|---|---:|---:|---:|
| 100% | 12 | 4 | 12 |
| 75% | 9 | 3 | 6 |
| 50% | 6 | 2 | 2 |

Keep the balanced masks fixed across intervals, seeds and matched controls. Each embedding and the final norm are shared globally. Exclude the disjoint 25% regime.

Use English C4 (`allenai/c4`, revision `1588ec454efa1a09f29cd18ddd04fe05fc8653a2`) with the pinned T5-Small SentencePiece tokenizer and EOS insertion. Use identical paired ordering and no cycling. For A–D use training shards 00000 and 00001. E uses 00000–00003. Keep the first 8 MiB of source text from validation shards 00000, 00001 and 00002 for monitor, tune and holdout respectively. Shuffle blocks of 65,536 segments and their internal order with the run seed. For A–D verify at least 281,600 segments of 1,025 IDs for 288,358,400 targets plus packing overhead. Keep separately bounded monitor, tune and holdout selections. The monitor uses 512 segments or 524,288 targets per observation. Reserve tuning and holdout data.

Train with 16 sequences per GPU instead of the older 512-sequence regime. Microbatches are 16 for 150M and 8 for 400M. Use BF16 Flash attention, FP32 parameters, state and synchronization, compiled features and fused cross-entropy. AdamW uses peak 0.0004, betas 0.9 and 0.95, epsilon 1e-8, matrix decay 0.1, vector decay 0 and global clip 1.0 within each optimizer. DiLoCo and combined apply outer Nesterov with rate 0.7 and momentum 0.9. DDP and synchronous SDP average gradients before clipping.

Use the same local-update schedule in every arm, including the synchronous controls. For update u starting at 1, the learning rate is 0.0004 × min(u/1,000, 1). Linear warmup starts at 0.0000004 and reaches 0.0004 on update 1,000. Hold that rate thereafter. Disable cosine decay and FLOP normalization. At equal tokens all arms now have identical learning rates. At equal FLOPs a cheaper step can move an arm through warmup sooner. Regenerate both calibration targets from the replacement DiLoCo runs and exclude all earlier trajectories from these analyses.

## Revised training costs

The existing training FLOP formula already excluded evaluation. The numbers below use the resolved shapes and small batch, replacing the earlier approximate plan. Aggregate across all four ranks. GB means 10⁹ bytes. The first six rows list H100 compute. Exact costs at H50, H200 and H400 include their own aggregation frequency.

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

Monitor at step zero and after synchronization every 200 updates in B–D or every 400 in E. A uses its own short fixture intervals. Full-model replicas score disjoint monitor slices without moving weights. For partial SDP and combined, rank 0 builds one temporary full-depth model, copies its local synchronized parameters, and receives each missing FP32 tensor once from a designated holder. It scores all 512 segments with evaluation microbatch four, discards the temporary model, and resumes with its original subnetwork. The other workers retain their partial models. Record the optional subnetwork slice scores separately.

| Model | Coverage | Missing blocks on rank 0 | Payload per observation | Send + receive operands |
|---|---|---:|---:|---:|
| 150M | 75% | 3 | 122,508,288 B | 245,016,576 B |
| 150M | 50% | 6 | 245,016,576 B | 490,033,152 B |
| 400M | 75% | 3 | 339,775,488 B | 679,550,976 B |
| 400M | 50% | 6 | 679,550,976 B | 1,359,101,952 B |

At 50%, 24 block copies were missing across four partial workers. A full-group broadcast of 12 blocks modeled 36 transfers because some recipients already held a block. A single evaluator needs only six. Count both send and receive submissions but count the transferred payload once. Record evaluation and diagnostic tokens, FLOPs, traffic and duration independently, including step zero.

## Stages A–D and sequencing

**A · Correctness.** Use seed 17. Verify NCCL holder means, exact interrupted/resumed state, D50 versus combined full coverage at H50, reconstruction against a separate assembly, rank-0 routing, preservation of training state and full counter reconciliation. Run eight short probes, D and both partial coverages at H4 on each size plus 150M DDP and SDP. Require finite training, sufficient memory and storage, and projected feasibility before research runs.

**B and C · Screening.** Seed 101. Use the same ordered intervals for both sizes. Run all three references and freeze the architecture's own target before any combined runs. Continue to each cap even after attaining the target. A negative B finding does not veto C.

| Slots | Method | H in order | Steps, 150M / 400M | Rounds, 150M / 400M |
|---|---|---|---|---|
| B1–3, C1–3 | DiLoCo | 50, 100, 200 | 2,400 / 2,400 | 48, 24, 12 for both |
| B4–6, C4–6 | Combined 75% | 50, 100, 200 | 3,200 / 3,200 | 64, 32, 16 for both |
| B7–9, C7–9 | Combined 50% | 50, 100, 200 | 4,200 / 4,400 | 84, 42, 21 / 88, 44, 22 |
| B10, B11 | DDP, SDP 50% | 1 | 2,400 / — | 2,400 / — |

For each model, Q is the median of the three step-1,600 reference monitor losses plus 0.02 nats per target token. Attainment requires two consecutive scheduled monitor losses at or below Q. Charge training through the second observation. Compare to the minimum **training** bytes through Q among D50, D100 and D200. Report incomplete references and never impute a crossing. The 400- and 800-step subsamplings change which observations can qualify, with no change to the training cost formula.

### Budget comparisons for B and C

1. **IsoFLOPs.** Take 50%, 75% and 100% of D100's 2,400-step training FLOPs, 166.424118 PFLOPs for 150M or 402.687462 for 400M. Approximate H100 equivalent steps are 3,035 and 4,129 for 150M at 75% and 50%, or 3,082 and 4,304 for 400M. Allow relative rounding tolerance 0.00001 only for FLOPs.
2. **IsoCommunication.** Compare against D100's 1,200- and 2,400-step training payloads, 43.540181 and 87.080362 GB for 150M or 112.011559 and 224.023118 GB for 400M. Cross-check with separate training operand budgets. No evaluation or control bytes enter either series.
3. **IsoTokens.** Compare at 400, 800, 1,200, 1,600, 2,000 and 2,400 steps, or 26.2144 through 157.2864 million training targets in equal increments.

Use the latest real full-model observation inside each budget. Record actual consumption, mismatch, any step cap and step-zero-only comparisons. No interpolation. Report training cost through Q in a table as a quality safeguard and selection rule. Timing stays operational.

**D · Independent confirmation if authorized.** For each architecture, freeze one eligible combined arm by minimum training bytes to Q, then training FLOPs, training tokens and slot ID. With no eligible arm, report a negative screen. Run all three references and the chosen arm with fresh seeds 202, 303 and 404, in the recorded randomized order per model and seed. Stop at the second qualifying observation or the existing caps. Evaluate up to 24 selected confirmation endpoints once on holdout. Never select from holdout.

Require all paired training-byte ratios below 1 and their median at most 0.80 against the cheapest eligible reference per seed. Require median training FLOP ratio at most 1.10 and training token ratio at most 1.80. Check paired holdout differences against every reference. Require the mean plus 1.8856 times sample SD divided by √3 to be at most 0.02 nats/token and no single difference above 0.04. Three seeds give limited precision. Wide uncertainty can leave the claim inconclusive.

Report H200 dominance separately. A pass on both sizes supports longer evaluation. A pass on only one calls for a scale-specific investigation. Two complete failures support deprioritizing this fixed-mask design. Missing evidence restricts conclusions to completed comparisons. A timeout, interrupted run or broken collective is an infrastructure outcome.

## Execution limits and evidence for A–D

Retain the original 22 h 39 min deadline including gaps. The allocations are 45 minutes for preparation, 45 for A, 198 for B, 315 for C, 216 and 420 for the two confirmations, 96 for holdout and 24 for export. Each B run has at most 18 minutes and each C run at most 35. The authorized protocol replacement overwrites A–C outputs in place while retaining consumed phase time and the absolute deadline. A fresh confirmation or holdout is outside this replacement.

Keep the resolved configs and hashes, assignment matrices, tokenizer and data identities, source hashes, hardware and versions, attempt reasons, telemetry, checkpoint manifests, training rounds, full-model observations and TensorBoard events. Separate evaluation work from training in all exported comparisons. See [STRESS.md](STRESS.md) for commands.

## Stage E

### Extended training to 10,000 updates

**Proposed follow-up, seed 101.** Does the training communication advantage survive as full-model loss falls? Can ordinary DiLoCo close the gap by synchronizing every 400 updates? Test whether 75% coverage preserves quality longer than 50% coverage. The primary objective is at least 20% lower modeled training transfer to the late target Q4 relative to the cheapest qualifying DiLoCo interval for each architecture.

The [150M screen](reports/stress_b_150m/README.md) motivates measuring more than one loss. At H200 the 50% arm saved 35.6% at the original two-observation target, but its qualifying loss was 0.0660 nats/token above DiLoCo’s. At the first observation matching DiLoCo’s actual qualifying loss, the saving was 17.2%. The 75% arm gave the lowest loss at both fixed communication budgets. These observations motivate the design and do not count as Stage E results.

**Proposed sequence.** Complete A–C, run E before committing resources to D, then confirm on fresh seeds if authorized. Preserve the B/C selection rule and D comparison above. Any change to D based on E, including adding H400 or a different candidate, requires a separate prospective amendment before examining confirmation seeds. E does not use the holdout.

### Matrix and training protocol

Run each row once at **both 150M and 400M**, with the model size included in the run ID. This gives 24 sequential four-GPU runs, 240,000 local updates per worker across runs and 2,250 synchronizations across both sizes. Every healthy run continues to 10,000 updates even after it qualifies. The synchronous controls remain in B.

| Slot per model | Method | Coverage | H | Updates | Synchronizations |
|---|---|---:|---:|---:|---:|
| E1 | DiLoCo | 100% | 50 | 10,000 | 200 |
| E2 | DiLoCo | 100% | 100 | 10,000 | 100 |
| E3 | DiLoCo | 100% | 200 | 10,000 | 50 |
| E4 | DiLoCo | 100% | 400 | 10,000 | 25 |
| E5 | Combined | 75% | 50 | 10,000 | 200 |
| E6 | Combined | 75% | 100 | 10,000 | 100 |
| E7 | Combined | 75% | 200 | 10,000 | 50 |
| E8 | Combined | 75% | 400 | 10,000 | 25 |
| E9 | Combined | 50% | 50 | 10,000 | 200 |
| E10 | Combined | 50% | 100 | 10,000 | 100 |
| E11 | Combined | 50% | 200 | 10,000 | 50 |
| E12 | Combined | 50% | 400 | 10,000 | 25 |

Use the architectures, fixed masks, optimizer, batch sizes, precision and NCCL settings above. Start every run from its paired initialization. Use 1,000 local updates of linear warmup followed by 9,000 updates at 0.0004, with cosine decay and FLOP normalization disabled. Train E from step zero on its expanded cache. A change in cache length can change the seeded shuffle order, so do not splice in B or C trajectories.

**Data capacity.** Freeze English C4 training shards 00000–00003 for E, with identical tokenizer, validation selections and paired sample order. Each update consumes 64 packed segments. Verify at least 640,000 usable segments of 1,025 IDs, equivalent to 655,360,000 training targets per run after packing. The two-shard B–D cache supports only 5,486 updates. The first four local shard sizes suggest capacity for 10,981 updates. Verify the source receipts, hashes and actual packing before starting. Do not cycle data. The 24 runs process 15,728,640,000 targets in aggregate, including repeated exposure across arms.

**Full-model monitoring.** Score at step zero and every 400 updates through 10,000. This gives 26 observations per run and 624 overall, all at initialization or synchronized states. Keep the same 512 segments, 524,288 targets and evaluation microbatch of four. Use the single rank-0 reconstruction described above for partial models. Record all evaluation, diagnostic and reconstruction costs separately. Only training work enters the three comparisons below.

### Estimated training costs at 10,000 updates

For fixed ownership, let each tensor have FP32 size sⱼ in bytes and kⱼ holders. One synchronization costs B_sync = Σⱼ 2(kⱼ − 1)sⱼ. At S updates the cumulative modeled training transfer is B_training = floor(S/H) × B_sync. For the separate operand count replace 2(kⱼ − 1) with kⱼ. Neither measures physical link traffic.

| Model | Coverage | Training PFLOPs at H100 | H50 GB | H100 GB | H200 GB | H400 GB |
|---|---:|---:|---:|---:|---:|---:|
| 150M | 100% | 693.434 | 725.67 | 362.83 | 181.42 | 90.71 |
| 150M | 75% | 548.266 | 529.66 | 264.83 | 132.41 | 66.21 |
| 150M | 50% | 403.098 | 333.64 | 166.82 | 83.41 | 41.71 |
| 400M | 100% | 1,677.864 | 1,866.86 | 933.43 | 466.71 | 233.36 |
| 400M | 75% | 1,306.725 | 1,323.22 | 661.61 | 330.80 | 165.40 |
| 400M | 50% | 935.585 | 779.58 | 389.79 | 194.89 | 97.45 |

All GB columns are modeled training transfer. Use exact integer training FLOPs including aggregation at the actual H in the analysis. Compare DiLoCo H400 directly with combined 50% H200. Their 10,000-step transfer estimates are close enough to test whether a longer full-model interval can explain the apparent gain.

### IsoValidationLoss · Primary comparison

For each architecture, complete E1–E4 first. At each calibration step t take the median of the four full-model DiLoCo monitor losses, averaging the two middle values, and add 0.02 nats per target token. Freeze all five thresholds, the source losses and the reference report hashes before starting E5–E12 for that architecture. Use separate targets for 150M and 400M.

| Target | Calibration step | Role |
|---|---:|---|
| Q1 | 2,000 | Early training |
| Q2 | 4,000 | Progress after warmup |
| Q3 | 6,000 | Intermediate quality |
| **Q4** | **8,000** | **Primary late target with 2,000 updates of headroom** |
| Q5 | 9,200 | Near-endpoint stress test |

For each target and run, find the first two consecutive scheduled losses at or below the threshold. Charge all training through the second observation. Report the step, loss, modeled training bytes, training operands, training FLOPs and training targets. For each combined arm compute R(Q) = its training bytes to Q divided by the minimum training bytes to Q among E1–E4. Report the identity of that reference at every target.

Require all four reference crossings for a complete comparison. If any are missing, label ratios against the available references as partial. An intact run that never qualifies is unreached by the cap. An interruption or missing evidence leaves an incomplete trajectory. Never assign a zero cost or an invented crossing.

**Check the actual loss gap.** Report the difference between each combined and reference loss at their respective qualifying observations. Also use every trained DiLoCo observation as a loss anchor. Locate the first single combined observation at least that good, record the training cost ratio and flag unmatched losses. This separate diagnostic quantifies how much the two-observation rule overshoots each target. It cannot replace the Q4 result or the later paired holdout check.

### IsoFLOPs

For each model, define the common training compute budget as the minimum estimated 10,000-step cost across the 12 planned configurations. Use 25%, 50%, 75% and 100% of that budget. Repeat with only DiLoCo and 75% coverage to examine their longer shared compute range. Compute the limits from the planned configurations even if a run is interrupted.

| Model and eligible coverage | 25% PFLOPs | 50% PFLOPs | 75% PFLOPs | 100% PFLOPs |
|---|---:|---:|---:|---:|
| 150M, all | 100.774 | 201.549 | 302.323 | 403.097 |
| 150M, 100% and 75% | 137.066 | 274.133 | 411.199 | 548.265 |
| 400M, all | 233.896 | 467.792 | 701.688 | 935.584 |
| 400M, 100% and 75% | 326.681 | 653.362 | 980.043 | 1,306.724 |

At the full common budget, approximate equivalent updates for DiLoCo, 75% and 50% are 5,813 / 7,352 / 10,000 for 150M and 5,576 / 7,160 / 10,000 for 400M. Select only the latest actual observation within the exact budget, allowing 0.001% relative rounding tolerance for FLOPs. Report the realized step, expenditure and signed difference from the budget. Do not interpolate.

### IsoCommunication

Define training transfer budgets as the following multiples of the model’s full DiLoCo transfer per synchronization. Use exact bytes for comparison. Repeat the analysis using the same multiples of DiLoCo’s training NCCL operands as separate operand budgets.

| Equivalent full-model synchronizations | 150M GB | 400M GB |
|---:|---:|---:|
| 8 | 29.03 | 74.67 |
| 16 | 58.05 | 149.35 |
| 24 | 87.08 | 224.02 |
| 48 | 174.16 | 448.05 |
| 72 | 261.24 | 672.07 |
| 96 | 348.32 | 896.09 |

Use the latest observed full-model loss within each budget, with no byte tolerance. Record actual spending, unused bytes, step, and whether the run reached its cap. Label a step-zero-only result explicitly. Show both the best loss available under each budget and the comparison restricted to trajectories that reach that budget. Include pairwise comparisons over the shared spending range. A run at its cap can leave substantial budget unused.

### Interpretation, plots and resources

- **IsoValidationLoss.** Plot full-model loss against cumulative training GB, bytes and savings at Q1–Q5, and actual qualifying loss gaps. Include the separate matched-loss curves and flag every unreached target.
- **IsoFLOPs.** Plot loss against cumulative training PFLOPs and at the four budget fractions. Show same-H differences and the lowest loss across H for each coverage.
- **IsoCommunication.** Plot loss at all six budgets, the best DiLoCo and combined results across H, and the operand sensitivity check. Mark capped trajectories and show budget utilization.
- **Reproducibility.** Retain per-run logs, TensorBoard events, full monitor curves, training counters, diagnostic counters, configuration and data hashes, assignment matrices, checkpoint manifests, attempt status and the calibration records. Report memory and duration for feasibility only.

At Q4, screen each qualifying combined arm against the cheapest qualifying DiLoCo reference. Seek a training byte ratio at most 0.80, a training FLOP ratio at most 1.10 and a training token ratio at most 1.80. Report all eight combined arms, the best by training bytes, and the result against H400 explicitly. Break ties by training FLOPs, training targets and slot ID. Savings confined to early targets support only an early-training claim. Report separately if 75% retains quality at later targets, if H400 matches or dominates combined training, or if the two model sizes disagree. Seed 101 supports exploratory conclusions only. Independent confirmation and the holdout safeguards in D remain necessary.

The preliminary estimate is 12.6–15.5 hours of training across both sizes. Allow a proposed **separate 18-hour allocation** including preparation and verification, subject to a throughput and storage review after C. Stage E is a research design. Its execution, compute allocation and any change to D require separate authorization.

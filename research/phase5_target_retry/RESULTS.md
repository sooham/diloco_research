# Results: authorized recovery of C32 seed 5

**The fresh retry completed, and the separate recovery-amended three-seed comparison passes the frozen communication and quality rules.** C32 used a median **50.34%** of the cheaper DiLoCo baseline's application bytes to the same target, or **52.58%** after removing baseline evaluation snapshots. That is about 49.7% and 47.4% less measured traffic respectively. The quality safeguard passed against both D8 and D32; this does not mean every C32 model had lower test loss.

The original nine-run study remains unchanged and historically incomplete. Its C32 seed-5 attempt was stopped by OS memory pressure, and the user subsequently authorized this one separately recorded restart. The new comparison combines that clean retry with the eight successful original endpoints. It is a recovery amendment on already-seen seeds, corpus and holdout, not a retroactive prospective pass. Exact communication including the failed work is unavailable because the interrupted attempt lost partial counters.

## Same configuration, one fresh attempt

D8 and D32 train full models and synchronize every 8 and 32 local steps; C32 trains fixed overlapping subnetworks and synchronizes every 32. This retry changed no model, optimizer, mask, data order, seed, learning rate, evaluation grid, quality threshold or resource limit. It started from scratch, using the original compute-normalized schedule and a maximum of 6,048 steps. Training stopped at the first two consecutive scheduled monitor losses at or below **Q = 2.051837249174714**.

The unchanged numerical/transport runtime is `8b9614a`. The external allocation/ledger wrapper was committed as `7d144ab`, separately SHA-bound in the approved freeze `b538cd3`. Six focused orchestration tests passed independently for implementer and reviewer before training. The once-only checkpoint test gate was `5831f8e`. See the [proposal](PROPOSAL.md), [freeze](freeze.json), [review](REVIEW.md) and [test gate](test_gate.json).

Two preflight samples 30.07 seconds apart showed normal pressure and unchanged swap-outs. Initial, step-160 and step-352 losses **and complete model-state hashes exactly matched** the original failed run. The retry continued beyond its original step-544 interruption and completed without a guard event. No applications were closed and no guards were relaxed.

The first qualifying loss was 2.0498443320 at step 1,696; the second was 2.0227153338 at step **1,888**. The exact second-crossing checkpoint was saved and tested once on all 1,281,920 holdout targets. All reported comparisons use that checkpoint.

## Communication to the same quality

These are exact application-protocol bytes through the confirming monitor evaluation. The favorable policy removes evaluation-snapshot traffic from the full-model baselines only; C32 retains all its traffic. D32 is the cheaper baseline in every seed under both policies.

| Seed | C32 bytes to Q | C32/D8 common | C32/D8 favorable | C32/D32 common | C32/D32 favorable |
|---:|---:|---:|---:|---:|---:|
| 4, retained | 1,090,220,652 | 0.130853 | 0.132320 | 0.503395 | 0.525827 |
| 5, fresh retry | 1,090,401,330 | 0.139081 | 0.140646 | 0.475568 | 0.496694 |
| 6, retained | 1,200,488,353 | 0.122418 | 0.123779 | 0.588870 | 0.615202 |
| Three-seed median | — | 0.130853 | 0.132320 | **0.503395** | **0.525827** |

All ratios are strictly below one, and both best-baseline medians are below the unchanged 0.80 threshold. The complete checkpoint/inspection/STOP boundary gives nearly identical best-baseline median ratios: 0.503422 common and 0.525852 favorable. These completed-stop costs are reported separately from the primary confirming-evaluation boundary.

## Stopping-model quality

Loss is nats per target byte; lower is better. All three C32 endpoints now qualify for the amended comparison.

| Seed | C32 test loss | C32−D8 | C32−D32 |
|---:|---:|---:|---:|
| 4 | 2.034720 | −0.035500 | −0.020193 |
| 5, retry | 2.064882 | −0.004763 | **+0.001407** |
| 6 | 2.045899 | −0.033716 | −0.015050 |

C32 seed 5 is slightly worse than D32 on the holdout, within the frozen tolerance. For the three paired differences, `U = mean + 1.885618084 × sample_sd / sqrt(3)` is −0.005876 versus D8 and +0.001005 versus D32. Both are below the 0.02 margin, and every individual difference is below 0.04. Thus both quality safeguards pass. The original early seed-5 checkpoint's diagnostic test remains in the original records and is not substituted into this comparison.

## Retry cost and failed-work overhead

| Boundary or resource | Clean retry |
|---|---:|
| Confirming evaluation | 1,090,401,330 application bytes; 231.172 seconds |
| Complete checkpoint/inspection/STOP | 1,090,613,699 bytes; 232.286 seconds |
| Once-only test/reload | 5,496,983 bytes; 23.354 seconds |
| All-in measured attempt, including test | 1,096,110,682 bytes; 255.640 seconds |
| Training | 1,888 steps; 59 synchronization rounds; 11.126498 estimated TFLOPs |
| Eleven monitor evaluations, including step zero | 4.063039 estimated TFLOPs |
| Once-only test | 3.612512 estimated TFLOPs |
| Training data | 1,933,312 target bytes; 15,104 unique segments, within the first epoch |
| Largest sampled summed training-process RSS | 1.841 GiB |

For seed 5, retained D8 required 2,040 steps and D32 required 2,304. The clean C32 retry therefore used fewer training examples and fewer estimated training FLOPs than both baselines. Other seeds' data and compute trade-offs remain visible in the [original results](../phase5_target/RESULTS.md); data use is not assumed equal across arms.

The failed attempt is still charged: 544 training steps, 3.205940 estimated training TFLOPs, 66.173 seconds through termination, at least 208,291,613 application bytes, and a separate 22.927-second diagnostic test costing 5,495,564 bytes. It completed three monitor evaluations; the partial fourth evaluation's work and missing traffic are unknown.

Including that failed attempt, seed-5 training through the successful confirming evaluation consumed **2,432 steps**, 14.332438 estimated training TFLOPs and 297.346 seconds. Its application traffic is **at least 1,298,692,943 bytes**. The corresponding lower-bound ratios are 0.566412 versus D32 under common accounting and 0.591574 under favorable accounting (0.165648 and 0.167513 versus D8). These are lower bounds on cost, so they **cannot establish exact failure-inclusive savings or a failure-inclusive screen pass**.

Including both attempts' completed stops and both once-only tests, the retained communication is at least **1,309,897,859 bytes**, and measured attempt time sums to **344.741 seconds**. Preparation, review, the 30-second preflight, integrity checks and waiting are additionally charged in the separate [one-attempt/two-hour ledger](ledger.json), closed after final review at 2234.053 active seconds (0.621 hours), within the two-hour limit. No original ledger was reopened or reset.

## What this establishes

This local recovery comparison supports the central feasibility hypothesis under the tested conditions: fixed overlapping subnetworks plus infrequent synchronization can reach the same full-model monitor target with less measured application communication while meeting the chosen holdout-quality tolerance. It does not establish a universal advantage, research novelty or an exact failure-inclusive communication benefit.

The experiment used four worker processes computing sequentially on one laptop, with a separate full-model evaluator. Counts include explicit payloads, headers, ACKs, norm/control traffic, snapshots and stopping messages; Python process bootstrap/configuration/descriptor transfer and physical WAN traffic remain unmeasured. FLOPs use the existing structural estimate and omit activation/normalization/softmax, clipping, copying, hashing, serialization and runtime work. Sampled RSS can miss temporal peaks and can double-count shared pages; no memory-saving claim follows. The holdout and seeds were already seen. Original frozen evidence remains immutable, no further retries are allocated, and no paid resources or Phase 6 work were used.

Exact outputs are retained in [analysis.json](analysis.json), the [retry report](results/retry01-lm-targetquality-C32-s5.json) and [evidence index](evidence_index.json). The original incomplete study remains in its [separate directory](../phase5_target/README.md).

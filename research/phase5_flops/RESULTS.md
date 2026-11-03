# Matched-compute exploratory results

The combined method used its cheaper local steps to achieve lower full-model test loss than both retained DiLoCo baselines on all three seeds. At the same synchronization interval, it also used about 15% fewer final training-and-monitoring application-protocol bytes. This is useful exploratory evidence for combining smaller updates with less frequent synchronization.

The original primary communication-to-quality screen remains incomplete because some retained DiLoCo runs did not reach Q. This follow-up does not change the original Phase 5 result. It uses already-seen seeds and test data, about 47–48% more training data for the combined method, and estimated structural FLOPs rather than measured hardware operations.

## What was matched

The common training budget is D32's original 2,048-step cost: **17,894,645,301,248 estimated FLOPs**. The [reviewed proposal](../phase5/FLOP_MATCHED_PROPOSAL.md) audits matrix forward/backward, AdamW and outer aggregation terms and their omissions. C8 synchronizes every eight local steps; C32 every thirty-two. Both start from scratch with the original seeds, masks, data order and peak LR 0.001, using compute-normalized warmup/cosine decay.

| Arm | Steps | Synchronizations | Training FLOPs, trillions | Common budget used | Training targets |
|---|---:|---:|---:|---:|---:|
| D8, retained | 2,048 | 256 | 17.902495859 | 100.043871% | 2,097,152 |
| D32, retained | 2,048 | 64 | 17.894645301 | 100% | 2,097,152 |
| C8, new | 3,032 | 379 | 17.876416633 | 99.898133% | 3,104,768 |
| C32, new | 3,008 | 94 | 17.726962561 | 99.062945% | 3,080,192 |

Rounding down to a complete synchronization round leaves 0.101867% unused for C8 and 0.937055% for C32. A further round exceeds the budget in both cases. D8's retained endpoint has 0.043871% more compute than the common cap. C8 processes 48.046875% more targets than D; C32 processes 46.875% more. These are additional unique training segments within the first epoch, not repeated extra epochs.

Every run has seventeen full six-block monitor evaluations, including initialization. Their total estimated forward cost is 6,279,242,186,752 FLOPs. Training-plus-monitor costs are therefore 24.181738045, 24.173887488, 24.155658820 and 24.006204748 trillion FLOPs for D8, D32, C8 and C32 respectively. Each selected endpoint's once-only full test costs another 3,612,512,092,160 estimated FLOPs over 1,281,920 target bytes. Evaluation is not hidden inside the training budget.

## Endpoint quality

All six new runs and their six gated test evaluations completed without numerical, protocol or resource failure. Test losses are nats per target byte; lower is better.

| Arm | Seed 1 | Seed 2 | Seed 3 | Mean |
|---|---:|---:|---:|---:|
| D8 | 2.029354123 | 2.044378474 | 2.076930278 | 2.050220958 |
| D32 | 2.024940190 | 2.095412248 | 2.083222345 | 2.067858261 |
| C8 | 1.898756469 | 1.911483752 | 1.915933720 | 1.908724647 |
| C32 | 1.903138501 | 1.917825554 | 1.940382559 | 1.920448871 |

The predeclared descriptive quality statistic is the paired mean difference plus `1.885618084 × sample SD / √3`, with margin 0.02 and individual-seed guard 0.04. All four comparisons pass these exploratory screens; every individual difference is negative.

| Combined minus baseline | Mean difference | Upper statistic | Largest seed difference |
|---|---:|---:|---:|
| C32 − D8 | −0.129772087 | −0.123381322 | −0.126215622 |
| C32 − D32 | −0.147409389 | −0.116739773 | −0.121801689 |
| C8 − D8 | −0.141496311 | −0.123068832 | −0.130597653 |
| C8 − D32 | −0.159133614 | −0.126774647 | −0.126183721 |

These are exploratory paired summaries, not fresh confirmatory confidence claims. The test set and seeds were already observed in the original study. The new source/configuration freeze and fixed endpoint selection prevented further within-follow-up tuning, but do not undo that prior exposure. The changed data quantity and compute-normalized schedule are part of the comparison; the improvement cannot be attributed to subnetworks alone under equal data.

## Communication at the compute-matched endpoint

The table gives means over three seeds in decimal GB (10⁹ bytes). Training-plus-monitor counters include initialization/control traffic, all updates, all seventeen evaluation snapshots, checkpoint controls and final STOP. Test evaluation/reload traffic is separate and also shown in an all-in column. Multiprocessing bootstrap/config/descriptor traffic and physical WAN traffic are unmeasured; these are measured application-protocol totals only.

| Arm | Training + monitor GB | Test application MB | All-in application GB | Mean training seconds | Mean test/reload seconds |
|---|---:|---:|---:|---:|---:|
| D8 | 7.870502 | 5.651272 | 7.876153 | 385.415 | 23.179 |
| D32 | 2.038870 | 5.651268 | 2.044521 | 339.633 | 22.885 |
| C8 | 6.711114 | 5.494453 | 6.716609 | 379.925 | 22.244 |
| C32 | 1.734338 | 5.494452 | 1.739832 | 336.399 | 22.314 |

The following are mean paired ratios of final training-plus-monitor bytes. The favorable-baseline policy removes baseline evaluation-snapshot traffic while charging all combined traffic. Ratios vary by less than 0.000001 across seeds; exact pairs are in [endpoint_summary.json](endpoint_summary.json).

| Comparison | Common-policy ratio | Favorable-baseline ratio |
|---|---:|---:|
| C32 / D32 | 0.850636616 | 0.888667500 |
| C32 / D8 | 0.220359220 | 0.222829527 |
| C8 / D8 | 0.852692063 | 0.862251052 |
| C8 / D32 | 3.291584946 | 3.438747533 |

At the same interval, C32 therefore saves 14.9363% of common-policy endpoint application bytes versus D32, or 11.1332% under the favorable-baseline policy. C8 saves 14.7308% versus D8, or 13.7749% under the favorable policy. C8 uses over three times D32's endpoint bytes. These endpoint comparisons are descriptive responses to the matched-compute question; no new pass threshold is attached, and they do not replace the frozen bytes-to-Q criterion.

## Communication to the unchanged target

Q remains **2.051837249174714 nats/target byte**. New runs require two consecutive values on their frozen compute-fraction monitor grid at or below Q; original baselines retain their original 128-step grid. Counts below come from the second qualifying evaluation record, before the subsequent checkpoint/inspection/STOP overhead. No interpolation or extra evaluations were used.

| Arm | Seed | Q step | Application bytes to Q | Seconds to Q |
|---|---:|---:|---:|---:|
| D8 | 1 | 1,920 | 7,378,614,856 | 360.629 |
| D8 | 2 | 2,048 | 7,870,197,877 | 384.371 |
| D8 | 3 | not attained | — | — |
| D32 | 1 | 1,792 | 1,784,365,835 | 297.023 |
| D32 | 2 | not attained | — | — |
| D32 | 3 | not attained | — | — |
| C8 | 1 | 2,080 | 4,605,470,637 | 262.040 |
| C8 | 2 | 2,272 | 5,030,049,816 | 284.664 |
| C8 | 3 | 2,272 | 5,030,049,929 | 285.093 |
| C32 | 1 | 1,888 | 1,090,076,221 | 210.567 |
| C32 | 2 | 2,080 | 1,200,329,429 | 234.913 |
| C32 | 3 | 2,080 | 1,200,329,469 | 234.475 |

All six new combined runs attain Q. Every available ratio is retained below; a missing baseline target remains censored, not zero cost or an inferred crossing.

| Combined / baseline | Seed 1 common / favorable | Seed 2 common / favorable | Seed 3 |
|---|---:|---:|---|
| C32 / D8 | 0.147735 / 0.149397 | 0.152516 / 0.154226 | D8 censored |
| C32 / D32 | 0.610904 / 0.638451 | D32 censored | D32 censored |
| C8 / D8 | 0.624165 / 0.631189 | 0.639126 / 0.646291 | D8 censored |
| C8 / D32 | 2.581013 / 2.697396 | D32 censored | D32 censored |

D32 is the cheaper attaining D baseline for seed 1. C32 uses 38.91% fewer common-policy bytes to Q on that available primary pair (36.15% fewer under the favorable policy), but seeds 2 and 3 do not supply the complete best-D comparison. Therefore the all-seed primary communication screen is **incomplete**, despite improved combined quality and all-seed combined target attainment. C8 also has an observed best-D byte failure on seed 1. The available same-interval pairs are narrower evidence, not replacements for the primary comparison.

Monitor observations are approximately compute-aligned but rounded down by less than one complete round, so crossing times have different step spacing. These are observed scheduled crossings, not exact continuous convergence times. The original baseline censoring was preserved rather than spending new attempts to extend or retune D.

## Resources, provenance and study limits

New measured training lasted about 2,148.97 seconds across six runs; test/reload added about 133.67 seconds. Preparation and review are charged separately through the shared active-time ledger. All **40 of 40 LM attempts** are now used; six of eight residual attempts were used. The two-hour run, 24-active-hour study, 10 GiB aggregate project, OS-pressure and sustained-swapping guards remained enabled. No paid resources or additional tuning were used. The parent closed the active session after final review: 17,549.135 charged LM-study seconds (4.875 hours), including preparation and review, within the 24-hour cap.

Maximum sampled training RSS sums across seeds were 1,986,461,696 bytes for C8 and 2,054,340,608 for C32, versus 2,132,312,064 for retained D8 and 2,127,806,464 for retained D32. These sums can double-count shared pages and their sampled maxima do not bound temporal peaks. They do not establish a 10% live-tensor memory saving or a joint memory screen. Workers computed sequentially in separate processes with the common measured transport; earlier concurrent profiling probes remain resource-censored and were not repeated. Socket-blocked time includes scheduling idle, so it is not pure network latency.

Reviewed source is `f21eb7f`; the approved configuration freeze is committed in `d7d4371`, and exact selected endpoints are recorded by the `570ad32` test gate. Later report/document commits do not change the frozen source fingerprints. Reports 41–46 retain exact per-attempt source copies, complete checkpoints, round logs and test identities. Original Phase 5's 50 indexed artifacts and all 23 saved-source/checkpoint/profile records passed historical verification against the unchanged original evidence index. New code never loaded original checkpoints across source revisions.

Evidence and figures:

- [Frozen analysis](analysis.json), [descriptive endpoint costs](endpoint_summary.json), [source/configuration freeze](freeze.json), [test selection gate](test_gate.json).
- [Loss versus training-plus-monitor compute](figures/loss_vs_estimated_total_flops.png), [loss versus communication](figures/loss_vs_application_bytes.png), [loss versus elapsed time](figures/loss_vs_elapsed_seconds.png), [loss versus training targets](figures/loss_vs_training_target_exposures.png).
- [Independent checker](review_checks.py), [evidence verifier](evidence.py), [evidence index](evidence_index.json), and [review](../phase5/FLOP_MATCHED_REVIEW.md).

The observed result supports a narrower statement: in this small CPU setting, allocating comparable estimated compute lets the combined method achieve better endpoint quality with fewer same-interval application bytes, while consuming more training data. Fresh independent evaluation and complete communication-to-quality comparisons would be needed before making a broader confirmatory claim.

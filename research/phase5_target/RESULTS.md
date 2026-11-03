# Results: fresh paired communication-to-quality study

**The prespecified three-seed primary screen is incomplete.** Eight runs reached the unchanged full-model quality target. C32 seed 5 was stopped by the operating system memory-pressure guard during evaluation, leaving no target cost for that seed. This is a resource-censored observation, not evidence that the method failed to converge. The nine-attempt plan allowed no retry or replacement, and none was performed.

The two complete paired seeds provide encouraging, limited evidence. C32 used **50.34% and 58.89%** of the cheaper full-model DiLoCo baseline's application traffic through the confirming target evaluation. Even after removing baseline evaluation snapshots, the ratios were **52.58% and 61.52%**. Both corresponding C32 stopping models had lower loss on the already-seen official holdout than either paired baseline. These two observations do not substitute for the frozen three-seed communication rule or quality safeguard.

All nine selected checkpoints were evaluated once. The early C32 seed-5 checkpoint was explicitly diagnostic and ineligible. No paid resources, extra training attempts, altered target, mask search, retries or Phase 6 work were used. Historical studies and their exhausted ledger remain unchanged.

## Frozen design and execution

The [proposal](PROPOSAL.md), [freeze](freeze.json), [review](REVIEW.md) and [test gate](test_gate.json) precede their respective measured work. Reviewed runtime source is `8b9614a`; source/configuration approval is `474cade`; the exact checkpoint test gate is `a9393eb`. Both implementer and reviewer ran all 57 training/protocol tests successfully before measurement. All runs used the same native optimizer/worker-process transport and accounting path, with strict exact-source checkpoints.

D8 and D32 train full models and synchronize every 8 and 32 local steps respectively. C32 trains the fixed overlapping subnetworks and synchronizes every 32. All three arms started fresh at paired seeds 4, 5 and 6, with four worker processes computing sequentially and a separate full six-block evaluator. Each local step exposes 1,024 target bytes across the workers.

The shared schedule budget was B = 17,894,645,301,248 estimated training FLOPs. LR warms up over B/16, peaks at 0.001, decays to 0.0001 at B and stays at that floor. A distinct 2B training cap permits at most 4,088 D8 steps, 4,096 D32 steps or 6,048 C32 steps, rounded down to complete synchronization rounds. Scheduled monitors occur at the last full round under each multiple of B/16. Each monitor uses the same 131,072-target prefix. Training stops at the first two consecutive scheduled losses at or below **Q = 2.051837249174714**; the second checkpoint is saved for the once-only test. No successful run exhausted its maximum allowance.

## Target attainment and communication

All byte values below are actual application-protocol sender counts. GB means decimal 10⁹ bytes. The primary boundary is through the confirming evaluation; the separate completed-stop column also includes its final checkpoint/inspection/STOP traffic. Favorable baseline accounting removes full-baseline evaluation-snapshot traffic and retains all C32 traffic.

| Seed | Arm | Confirming step | Confirming monitor loss | To-Q common bytes | To-Q favorable policy bytes | Completed-stop common bytes |
|---:|---|---:|---:|---:|---:|---:|
| 4 | D8 | 2,168 | 2.030996 | 8,331,668,441 | 8,239,278,378 | 8,331,972,108 |
| 4 | D32 | 2,176 | 2.017504 | 2,165,736,237 | 2,073,344,969 | 2,166,039,886 |
| 4 | C32 | 1,888 | 1.991022 | 1,090,220,652 | 1,090,220,652 | 1,090,432,885 |
| 5 | D8 | 2,040 | 2.024670 | 7,840,068,992 | 7,752,811,808 | 7,840,372,656 |
| 5 | D32 | 2,304 | 2.026458 | 2,292,840,958 | 2,195,316,804 | 2,293,144,609 |
| 5 | C32 | — | — | unavailable | unavailable | incomplete; retained lower bound 208,291,613 |
| 6 | D8 | 2,552 | 2.043284 | 9,806,464,003 | 9,698,675,270 | 9,806,767,679 |
| 6 | D32 | 2,048 | 2.023589 | 2,038,631,989 | 1,951,373,600 | 2,038,935,634 |
| 6 | C32 | 2,080 | 1.996304 | 1,200,488,353 | 1,200,488,353 | 1,200,700,587 |

The baseline floor extension mattered: D32 seed 5 remained above Q at 2,048 steps, and D8 seed 6 needed 2,552 steps for confirmation. D32 seed 4's loss at 1,920 was 2.0518483203, just above Q; it correctly did not count as a crossing. No tolerance was widened.

| Seed | C32/D8 common | C32/D8 favorable | C32/D32 common | C32/D32 favorable | Cheaper baseline |
|---:|---:|---:|---:|---:|---|
| 4 | 0.130853 | 0.132320 | 0.503395 | 0.525827 | D32 |
| 5 | incomplete | incomplete | incomplete | incomplete | both D costs available; C absent |
| 6 | 0.122418 | 0.123779 | 0.588870 | 0.615202 | D32 |

Each available pair is below the frozen 0.80 median-screen level, but **no prescribed three-seed median or aggregate pass is computed**. The missing C32 seed cannot be imputed. At the realizable completed-stop boundary, the C32/D32 ratios are 0.503422 and 0.588886 under common accounting, or 0.525852 and 0.615215 under favorable baseline accounting. These are descriptive stop-cost checks, not a replacement primary threshold.

![Recorded loss versus measured application communication](figures/loss_vs_application_bytes.png)

The curves show all retained observations. The cross is C32 seed 5's last complete observation at step 352; no curve is invented for its interrupted evaluation at step 544. See the [figure notes](figures/README.md) for axes and boundaries.

## Stopping-model quality

All full tests contain 1,281,920 target bytes. Losses are nats per target byte, lower is better. Each eligible test loads the exact second-crossing checkpoint; no later fixed-cap endpoint is substituted.

| Seed | D8 test loss | D32 test loss | C32 test loss | C32−D8 | C32−D32 | Eligibility |
|---:|---:|---:|---:|---:|---:|---|
| 4 | 2.070219 | 2.054913 | 2.034720 | −0.035500 | −0.020193 | all three confirmed Q |
| 5 | 2.069646 | 2.063475 | 2.504310 | not a target-model comparison | not a target-model comparison | C32 checkpoint 352 diagnostic only |
| 6 | 2.079614 | 2.060949 | 2.045899 | −0.033716 | −0.015050 | all three confirmed Q |

Both available C32 differences favor the combined model. The frozen safeguard requires three eligible paired differences, `U = mean + 1.885618084 × sd / sqrt(3) <= 0.02`, with each difference `<=0.04`. It remains **incomplete**; no two-seed U or substituted early checkpoint is used to claim a pass. The official holdout had already been examined in earlier studies, so this is a prospective fresh-seed local replication on a previously examined corpus/holdout, not untouched confirmatory testing.

## Compute, data and elapsed cost

These are the unchanged structural FLOP estimates: matrix multiply-add counts as two operations; backward is twice matrix forward; AdamW and aggregation follow the reviewed convention. Normalization, activation/softmax/loss, clipping, hashing, serialization, copying and runtime work are omitted. FLOPs are not hardware counters. Monitor FLOPs include completed evaluations separately from training. All arms stayed within their first training epoch.

| Seed | Arm | Consumed steps | Training TFLOPs | Completed monitor TFLOPs | Training targets (millions) | Attempt through stop (s) | Test/reload (s) | Max sampled summed RSS (GiB) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 4 | D8 | 2,168 | 18.951 | 6.649 | 2.220032 | 409.046 | 23.263 | 1.689 |
| 4 | D32 | 2,176 | 19.013 | 6.649 | 2.228224 | 364.210 | 22.935 | 1.882 |
| 4 | C32 | 1,888 | 11.126 | 4.063 | 1.933312 | 225.659 | 23.397 | 1.771 |
| 5 | D8 | 2,040 | 17.833 | 6.279 | 2.088960 | 407.493 | 22.961 | 2.016 |
| 5 | D32 | 2,304 | 20.131 | 7.018 | 2.359296 | 383.753 | 23.490 | 1.842 |
| 5 | C32 | 544 | 3.206 | 1.108† | 0.557056 | 66.173 | 22.927 | 1.912 |
| 6 | D8 | 2,552 | 22.308 | 7.757 | 2.613248 | 504.306 | 23.455 | 1.885 |
| 6 | D32 | 2,048 | 17.895 | 6.279 | 2.097152 | 366.953 | 23.472 | 1.936 |
| 6 | C32 | 2,080 | 12.258 | 4.432 | 2.129920 | 254.758 | 23.055 | 1.701 |

† C32 seed 5 completed 544 training steps, but its evaluation at 544 was interrupted. The report counts the three completed monitor evaluations; unknown partial evaluation FLOPs and traffic are unavailable, not zero. Its retained checkpoint contains only 352 steps. All elapsed work, including the interrupted evaluation and the diagnostic test/reload, is charged.

At Q, C32 used fewer estimated training FLOPs than either baseline in both complete seeds. Relative to D32 it consumed 13.2% fewer training targets in seed 4 and 1.6% more in seed 6. Thus data use is not assumed equal or uniformly lower. Exact unique-segment counts, training and monitor FLOPs through each evaluation, and elapsed time to the confirming observation are retained in [analysis.json](analysis.json).

Each official test costs another 3.612512 TFLOPs. The nine attempts consumed 2,982.353 seconds through termination, plus 208.955 seconds of test/reload time. Their recorded structural training total is 142.721848 TFLOPs, completed monitor total 50.233937 TFLOPs, and test total 32.512609 TFLOPs; the censored partial evaluation remains unquantified. Training exposed 18,227,200 target bytes in total. The [new ledger](ledger.json) additionally charges preparation, review and active-session waiting against six hours; it is closed at 5840.648 charged active seconds (1.622 hours), below the six-hour cap. The original ledger is not reopened.

Test/reload communication is separate: about 5.652 MB for each D checkpoint and 5.496 MB for each C checkpoint. All-in recorded common application bytes, including training/monitoring, final checkpoint/STOP and once-only test/reload, are:

| Seed | D8 all-in bytes | D32 all-in bytes | C32 all-in bytes |
|---:|---:|---:|---:|
| 4 | 8,337,623,665 | 2,171,691,441 | 1,095,928,460 |
| 5 | 7,846,024,214 | 2,298,796,169 | at least 213,787,177; incomplete |
| 6 | 9,812,419,234 | 2,044,587,192 | 1,206,196,166 |

The frozen primary boundary remains the confirming evaluation. All-in bytes do not redefine it. FLOP, data and time plots are available in [figures](figures/README.md).

## Resource censoring and interpretation limits

C32 seed 5 was terminated at step 544 by `MemoryError: OS memory-pressure warning`, after 66.173 seconds. The reported evaluator EOF followed termination and is not evidence of a protocol or numerical defect. The largest sampled project RSS sum was 2,052,898,816 bytes, below the project ceiling, while host occupancy immediately before termination was about 16.46 decimal GB. The OS guard is a separate machine-wide condition. Its offending sample is not copied into `Monitor.samples` because the guard raises first; the failure reason retains the signal. We do not identify another application as the cause or infer an uncaptured peak from sampled RSS.

All training children exited. Two recovery samples 42.6 seconds apart showed normal pressure and unchanged swap-out counts before the next allocated run. Guards and caps were unchanged; no user applications were closed. Remaining runs and all once-only tests completed without another guard event. The censored training slot remains used and its traffic lower bound cannot support a savings claim.

Summed process RSS may double-count shared pages, and a sampled maximum is not an upper bound on the temporal peak. No native memory profiling or memory-improvement claim was added. Four sequentially computing worker processes on one laptop do not establish multi-machine throughput. Explicit frame headers, payloads, ACKs, control/norm traffic, monitor snapshots and stopping messages are counted; multiprocessing bootstrap/configuration/descriptor transfer and physical WAN traffic are unmeasured. Blocked socket-operation time includes scheduling idle and must not be treated as pure network latency or summed as wall time.

The outcome is a completed bounded study with an **incomplete primary research comparison**. It supplies two positive observed target-cost/quality pairs and establishes target costs for all six fresh baseline runs, but does not establish a three-seed pass, a universal advantage, manuscript-scale performance or novelty. No expansion follows automatically from this result.

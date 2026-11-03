# Phase 5 local combination screen

Status: complete. Independent numerical, accounting and retained-artifact checks passed.

The primary C32 configuration (synchronization every 32 local steps) did not satisfy the predeclared all-seed target
attainment requirement: only seed 1 reached Q; seeds 2 and 3 exhausted the
2,048-step allowance without reaching it. D8 seed 3 and D32 seeds 2/3 also did not reach Q,
making the primary comparison against the best of both full DiLoCo intervals
incomplete. These are target misses in otherwise complete, finite training
runs, not numerical or protocol failures. All 16 confirmations completed.
C8 and O each attained Q in all three seeds; D8 attained it in seeds 1/2,
D32 in seed 1, and C32 in seed 1. The optional three-quarter-overlap diagnosis
was not triggered because C8 attained Q in all three seeds.

C32 also failed the endpoint-test quality screen against both full DiLoCo
baselines, including the individual-seed guard against D8. C8 (every 8 local steps) passed the
quality screen against D32 but failed it against D8, and its seed-1 bytes-to-Q
were higher than D32's. **Neither combined arm establishes the predeclared
communication-at-preserved-quality result in this tested setting.** C8 does
show lower measured communication to Q than standard OSP, with additional data
and higher endpoint test loss. Both concurrent profiling probes were
resource-censored; no joint memory result is established. All 18 selected
official-test evaluations completed successfully, once each.

## Scope and frozen decisions

This is the bounded CPU feasibility screen in the
[Phase 2 experiment contract](../phase2/EXPERIMENTS.md), using four workers,
fixed overlapping subnetworks, the same six-block 1,239,040-parameter byte LM,
and paired initialization/data streams. A half-coverage worker owns 842,496
parameters and executes four blocks; evaluation always uses the released full
six-block model. Tied weights count once. Every 2,048-step endpoint consumed
2,097,152 training target bytes from 16,384 unique training segments, without
cycling the corpus.

The immutable [freeze](freeze.json) preserves Q = 2.051837249174714 nats per
target byte and its original Phase 4 file hash. A target crossing requires two
consecutive 128-step monitor evaluations at or below Q; costs stop after the
second evaluation. No last observed cost is substituted for a successful
bytes/time-to-Q result. The endpoint selection, analysis margins, mask,
synchronization intervals and training schedule were frozen before confirmation
or official test access.

Both C tuning trials used H=8 and seed 0. Mean tune losses at steps 128/256 were
2.6861927919089794 for LR 0.0003 and 2.6323645375669003 for LR 0.001. The
predeclared selector chose 0.001; C32 and both untuned ablations inherit it.
R/O/D also use their Phase 4 selected rate 0.001. The reviewed implementation
source is `58304d7`; the implementation gate precedes every measured C run.
Exact source snapshots, runtime/data identity and native optimizer state are
retained for every attempt.

The measured runtime is Python 3.12.12 / PyTorch 2.9.1 on macOS arm64, Apple M1
Pro with 16 GiB, CPU FP32, two PyTorch threads and one interop thread per worker.
Deterministic algorithms are enabled. No paid resources, GPU/MPS backend,
pretrained model or external telemetry was used.

## Complete endpoint quality

The [test gate](test_gate.json) selected all 18 step-2,048 checkpoints before
test preparation. The [test manifest](test_manifest.json) records the pinned
WikiText revision, CC BY-SA 3.0/GFDL attribution, parquet/UTF-8 hashes and frozen
configuration hash. The official test contains 4,358 rows, 1,292,013 UTF-8
bytes, 10,015 complete segments and 1,281,920 target bytes; 78 trailing bytes
are discarded. It did not change the training/validation manifest. Every test
row below has complete status and a complete selected endpoint.

| Arm | Seed | Final monitor nats/byte | Test nats/byte | Test bits/byte | Test byte perplexity |
|---|---:|---:|---:|---:|---:|
| R | 1 | 1.935784 | 1.982437 | 2.860052 | 7.260416 |
| O | 1 | 1.967008 | 2.014290 | 2.906006 | 7.495403 |
| O | 2 | 2.010453 | 2.054988 | 2.964721 | 7.806743 |
| O | 3 | 2.001473 | 2.047470 | 2.953875 | 7.748276 |
| D8 | 1 | 1.987033 | 2.029354 | 2.927739 | 7.609170 |
| D8 | 2 | 2.006298 | 2.044378 | 2.949415 | 7.724356 |
| D8 | 3 | 2.036911 | 2.076930 | 2.996377 | 7.979935 |
| D32 | 1 | 1.981481 | 2.024940 | 2.921371 | 7.575658 |
| D32 | 2 | 2.064100 | 2.095412 | 3.023041 | 8.128791 |
| D32 | 3 | 2.049688 | 2.083222 | 3.005455 | 8.030304 |
| C8 | 1 | 1.996892 | 2.044621 | 2.949765 | 7.726229 |
| C8 | 2 | 2.030512 | 2.074599 | 2.993013 | 7.961351 |
| C8 | 3 | 2.028867 | 2.070668 | 2.987343 | 7.930122 |
| C32 | 1 | 2.015187 | 2.061868 | 2.974647 | 7.860643 |
| C32 | 2 | 2.065412 | 2.106889 | 3.039598 | 8.222619 |
| C32 | 3 | 2.058404 | 2.101556 | 3.031905 | 8.178888 |
| C1 | 1 | 2.576668 | 2.591304 | 3.738461 | 13.347165 |
| A32 | 1 | 2.291885 | 2.319070 | 3.345711 | 10.166218 |

The three-seed test summaries are descriptive, using sample standard deviation:

| Arm | Mean nats/byte | Sample SD | Range |
|---|---:|---:|---:|
| O | 2.038916 | 0.021656 | 2.014290–2.054988 |
| D8 | 2.050221 | 0.024320 | 2.029354–2.076930 |
| D32 | 2.067858 | 0.037665 | 2.024940–2.095412 |
| C8 | 2.063296 | 0.016292 | 2.044621–2.074599 |
| C32 | 2.090104 | 0.024598 | 2.061868–2.106889 |

The frozen quality rule requires the one-sided 90% paired upper bound
`U = mean(d) + 1.885618084 × sd(d)/sqrt(3)` to be at most 0.02 against **both**
D intervals, and every individual difference to be at most +0.04. Positive
differences below mean higher combined-method loss.

| Comparison | Differences, seeds 1 / 2 / 3 | Mean | Sample SD | Range | U | Quality screen |
|---|---|---:|---:|---|---:|---|
| C32 − D8 | +0.032514 / +0.062510 / +0.024626 | 0.039883 | 0.019988 | 0.024626–0.062510 | 0.061644 | fails bound and seed-2 guard |
| C32 − D32 | +0.036928 / +0.011476 / +0.018334 | 0.022246 | 0.013169 | 0.011476–0.036928 | 0.036583 | fails bound |
| C8 − D8 | +0.015267 / +0.030220 / −0.006262 | 0.013075 | 0.018340 | −0.006262–0.030220 | 0.033041 | fails bound |
| C8 − D32 | +0.019681 / −0.020814 / −0.012554 | −0.004562 | 0.021397 | −0.020814–0.019681 | 0.018732 | passes |

C8's mean difference from D8 is within 0.02, but its upper bound is not. This
means quality preservation is insufficiently established under the predeclared
rule; it is not a powered proof of inferiority. C32 has both a failed paired
bound and a concrete per-seed guard violation. No margin or target was widened.

C1 and A32 both learned finite models but did not reach Q. Their test losses
were substantially higher than seed-1 C32's. C1 uses local AdamW plus outer
Nesterov every step, not averaged-gradient OSP. A32 uses endpoint averaging
with eta=1 and mu=0, retaining local Adam moments. These untuned one-seed
ablations show that those substitutions performed poorly at the inherited
settings; they do not establish a universally optimal interval or outer rule.

## Measurement boundaries

All Phase 5 baselines and combined arms use the same real socket framing,
sender counters, separate owned-only worker processes and full-model evaluator.
The coordinator handles metadata and release decisions, not model-tensor
aggregation. Main-screen computation is sequential across the four processes;
the two allocated probes run the workers concurrently. Reported elapsed times
are laptop observations, not multi-machine throughput estimates.

Application bytes include actual protocol payloads, serialized headers, ACKs,
scalar clipping norms, barriers, inspection, initialization/checkpoint controls
and evaluation snapshots. Per-worker counters expose reducer imbalance.
Stdlib multiprocessing bootstrap/configuration/descriptor-transfer IPC is
unmeasured setup traffic; canonical manifest length and recipient count are
metadata-size indicators only. Startup time and sampled RSS include this setup.
No physical network or WAN bytes were measured. Communication findings therefore
concern measured training/evaluation application-protocol traffic, not every
host IPC byte or deployment cost.

To-Q columns use the stored evaluation records, before the following checkpoint.
Final counters include the final checkpoint and STOP traffic. Official-test
reload/evaluation is reported separately from training completion and to-Q work.
The favorable full-baseline comparison removes its entire snapshot/evaluation
protocol category while retaining all C traffic. This conservative comparison
does not remove the baseline's measured evaluation time or computation.

Endpoint `socket_wait_seconds` is blocked socket-operation time, including
waiting for coordinator commands while other workers compute sequentially,
as well as send/receive blocking. It is not pure transport latency. Worker
intervals overlap and are not summed as elapsed wall time.

The FLOP convention counts multiply-add as two operations, structural matrix
forward work, an estimated two-forward backward cost, optimizer arithmetic and
family-specific aggregation. Nonmatrix operations are documented omissions;
these are estimates, not hardware instruction counts. Full evaluation compute
is additional. The secondary compute budget was frozen numerically at
12,069,421,318,144 training FLOPs. Each arm uses its last existing scheduled
evaluation at or below that budget, without interpolation or extra training.

## Target-attainment costs

GB means 1,000,000,000 bytes; TFLOPs means 10^12 estimated operations. The final
column separates training and full-model monitor evaluation compute. Each row
uses the confirming evaluation record, including its work and protocol traffic.
All five target-censored runs completed 2,048 steps; their last measured costs
are shown separately below rather than as successful costs to Q.

| Arm | Seed | Q step | Protocol GB to Q | Seconds to Q | Million training targets to Q | Training + evaluation TFLOPs to Q |
|---|---:|---:|---:|---:|---:|---:|
| R | 1 | 1536 | 46.603779 | 462.74 | 1.572864 | 13.432 + 4.802 |
| O | 1 | 1664 | 29.036743 | 326.19 | 1.703936 | 9.817 + 5.171 |
| O | 2 | 1792 | 31.269997 | 353.90 | 1.835008 | 10.572 + 5.541 |
| O | 3 | 1792 | 31.269996 | 352.99 | 1.835008 | 10.572 + 5.541 |
| D8 | 1 | 1920 | 7.378615 | 360.63 | 1.966080 | 16.784 + 5.910 |
| D8 | 2 | 2048 | 7.870198 | 384.37 | 2.097152 | 17.902 + 6.279 |
| D8 | 3 | not reached | — | — | — | — |
| D32 | 1 | 1792 | 1.784366 | 297.02 | 1.835008 | 15.658 + 5.541 |
| D32 | 2 | not reached | — | — | — | — |
| D32 | 3 | not reached | — | — | — | — |
| C8 | 1 | 2048 | 4.563304 | 273.43 | 2.097152 | 12.075 + 6.279 |
| C8 | 2 | 2048 | 4.563305 | 274.37 | 2.097152 | 12.075 + 6.279 |
| C8 | 3 | 2048 | 4.563305 | 272.90 | 2.097152 | 12.075 + 6.279 |
| C32 | 1 | 1920 | 1.134902 | 229.98 | 1.966080 | 11.315 + 5.910 |
| C32 | 2 | not reached | — | — | — | — |
| C32 | 3 | not reached | — | — | — | — |

At the common 2,048-step cap, the censored rows consumed 2.097152 million
training targets each. Final protocol costs, including the final checkpoint
and shutdown, were D8 seed 3: 7.870502 GB; D32 seeds 2/3: 2.038870 GB each;
C32 seeds 2/3: 1.210440/1.210441 GB. These are censored endpoint costs, not
bytes-to-Q observations. Complete exact counters and per-endpoint categories
remain in the JSON reports.

## Paired communication comparisons

Each D cell is the common-policy ratio followed by the favorable full-baseline
ratio. C retains its snapshots under both policies. A missing finite ratio
means at least one paired arm did not attain Q; endpoint bytes are not used as
a denominator. Every seed is shown, including those after the first censored
pair in the frozen analysis helper.

| Seed | C8 / D8 | C8 / D32 | C32 / D8 | C32 / D32 | C8 / O | C32 / O |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 0.618450 / 0.625410 | 2.557382 / 2.672699 | 0.153810 / 0.155541 | 0.636025 / 0.664705 | 0.157156 | 0.039085 |
| 2 | 0.579821 / 0.586321 | not estimable | not estimable | not estimable | 0.145932 | not estimable |
| 3 | not estimable | not estimable | not estimable | not estimable | 0.145932 | not estimable |

C32 seed 1 used 36.4% fewer common-policy bytes than the cheaper attaining full
baseline, D32; the favorable-baseline reduction was 33.5%. It required 1,920
rather than 1,792 local steps: 7.1% more training targets. Its estimated training
compute and observed sequential wall time were lower. This one-seed trade-off
does not establish the required three-seed primary result.

C8 used fewer bytes than the same-H D8 in both available pairs, but there is no
complete three-seed D8 target comparison. C8 seed 1 required 2.557 times D32's
common-policy bytes to Q, violating the required all-ratios-below-one condition
against the best tested full baseline. Thus the incomplete best-D aggregate
does not conceal a successful secondary best-baseline byte screen.

C8/O is the only complete three-seed combined/baseline target comparison.
Its median ratio is 0.145932, mean 0.149674, sample SD 0.006480 and range
0.145932–0.157156. It satisfies the predeclared secondary byte screen versus
standard OSP. C8 required 2,048 local steps in every seed, versus O's
1,664/1,792/1,792: 23.1%/14.3%/14.3% more training targets. This is a
communication/data trade-off; it does not replace the full-DiLoCo question.
C8's endpoint test loss was higher than O in every seed, by
0.019611–0.030331 nats/byte (mean 0.024380). The secondary byte result is not a
claim of preserved endpoint quality against OSP.

## Compute and elapsed-time trade-offs

At the frozen 12.069421-TFLOP training budget, the last eligible scheduled
monitor evaluations were:

| Arm | Step | Million training targets | Actual training TFLOPs | Monitor losses, seeds 1 / 2 / 3 |
|---|---:|---:|---:|---|
| R | 1280 | 1.310720 | 11.193620 | 2.070818 / — / — |
| O | 1920 | 1.966080 | 11.326998 | 1.972295 / 2.013893 / 2.012104 |
| D8 | 1280 | 1.310720 | 11.189060 | 2.186088 / 2.208709 / 2.263829 |
| D32 | 1280 | 1.310720 | 11.184153 | 2.140952 / 2.233954 / 2.227306 |
| C8 | 1920 | 1.966080 | 11.320158 | 2.015258 / 2.045553 / 2.046879 |
| C32 | 2048 | 2.097152 | 12.069421 | 2.015187 / 2.065412 / 2.058404 |

The grid leaves different unused compute budgets. C32 consumed 60% more
training targets than the selected D checkpoints and more of the allowed FLOPs;
its lower monitor losses at these points are a distinct compute/data comparison,
not a replacement for the matched-step test screen. No extra training or
interpolated checkpoint was used.

Full 2,048-step training-attempt times include worker initialization,
synchronization, monitor evaluation, checkpointing and shutdown. Each row
consumed 2.097152 million training targets; every full run additionally used
6.279242 estimated TFLOPs for its 17 monitor evaluations.

| Arm | Seconds, seeds 1 / 2 / 3 | Mean ± sample SD seconds | Range seconds | Training TFLOPs |
|---|---|---:|---:|---:|
| R | 615.787 / — / — | 615.787 (n=1) | — | 17.909791 |
| O | 401.242 / 403.799 / 403.015 | 402.685 ± 1.310 | 401.242–403.799 | 12.082131 |
| D8 | 385.016 / 385.196 / 386.032 | 385.415 ± 0.543 | 385.016–386.032 | 17.902496 |
| D32 | 339.609 / 339.036 / 340.255 | 339.633 ± 0.610 | 339.036–340.255 | 17.894645 |
| C8 | 274.079 / 275.049 / 273.522 | 274.217 ± 0.773 | 273.522–275.049 | 12.074836 |
| C32 | 245.511 / 245.397 / 245.814 | 245.574 ± 0.215 | 245.397–245.814 | 12.069421 |
| C1 | 543.613 / — / — | 543.613 (n=1) | — | 12.125368 |
| A32 | 244.650 / — / — | 244.650 (n=1) | — | 12.069421 |

These sequential-compute laptop times do not establish distributed speedup.
The 18 official-test reload/evaluations add 412.588 seconds total
(22.576–23.573 seconds each), 99,507,459 application-protocol bytes and
65.025218 estimated forward TFLOPs, recorded separately. Test pressure remained
normal; the largest sampled aggregate RSS sum was 1,978,400,768 bytes.

As an example of reducer imbalance, complete seed-1 D32 sent 2,038,869,870
protocol bytes, with a maximum worker contribution of 1,053,082,030 bytes and
65,061 frames. C32 sent 1,210,439,952 bytes, with maximum worker contribution
510,416,129 bytes and 40,485 frames. Maximum observed explicit frame-buffer
bytes were 525,152 in both. Maximum training-worker blocked socket-operation
times were 256.259/187.322 seconds for D32/C32, including scheduling idle;
they are not transport latencies or additive wall times. The reports retain
every endpoint's counters, category breakdown and blocked-operation time.

## Resource interpretation

The pre-training C32 resource attempt completed 32 steps with normal OS memory
pressure and a maximum sampled aggregate RSS sum of 1,941,028,864 bytes. Its
training payload was exactly 17,047,552 bytes and its full snapshot payload
4,956,160 bytes, matching the independent arithmetic. The corresponding full
DiLoCo training payload is 29,736,960 bytes per round. The same-H payload ratio
0.5732782369 is a message-size fact, not a bytes-to-quality result.

Both allocated concurrent probes were stopped by the OS memory-pressure guard
during their first local round. The coordinator's EOF was a consequence of
terminating workers after that resource signal, not evidence of a separate
protocol defect. Neither probe published a training round or checkpoint; the
entire requested 32-step round was conservatively charged. Neither was retried.
All child processes exited, and normal pressure was verified after each stop.

| Probe | Requested steps | Charged steps | Released steps | Elapsed seconds | Maximum retained aggregate RSS bytes | Retained protocol bytes, lower bound |
|---|---:|---:|---:|---:|---:|---:|
| D32, attempt 39 | 128 | 32 | 0 | 9.903090 | 3,660,021,760 | 5,274,036 |
| C32, attempt 40 | 128 | 32 | 0 | 9.865790 | 3,426,648,064 | 5,231,683 |

Worker initialization traces and the initial evaluator trace were saved.
Observed native CPU allocator maxima during initialization were 14,868,480
bytes per D32 worker and 10,109,952 per C32 worker; initial evaluation observed
16,793,728 bytes in both probes. These omit trained Adam state, completed local
work and synchronization, and cannot establish the required peak-memory saving.
The interrupted local-round profiler never wrote its trace. Profiling overhead
is included in process RSS. The full 128-step concurrent LM parity/resource
comparison therefore remains incomplete; the pre-run exact concurrent residual
tests and completed separate-process sequential LM confirmations remain distinct
evidence.

RSS samples include coordinator, evaluator and all workers, conservatively
double-count shared pages, and can miss sub-sample peaks. Total host occupancy
also includes unrelated applications; retained occupied-host maxima were
16,518,070,272/16,509,779,968 bytes for D32/C32. The pressure-triggering sample is
not present in the retained RSS series because the guard raises before the
monitor copies it; the recorded failure reason retains the signal. Last retained
samples showing normal pressure must not be interpreted as absence of the stop.
These truncated observations are not comparable completed-probe memory peaks.
Even the planned selected-phase profiler did not cover every inner step.
No joint communication-and-memory claim is established.

## Artifacts and limits

Phase 5 used 23 LM attempts: one resource check, two tuning trials, 16
confirmations, two ablations and two resource-censored concurrent probes.
Combined with Phase 4, the shared ledger contains **34 of 40 LM attempts**;
the residual sanity study remains at **6 of 8**. No attempt/time budget reset
occurred. The Phase 5 training-attempt reports sum to 6,452.748 seconds;
official-test reload/evaluation adds 412.588 seconds. These sums exclude
separately charged preparation/review/idle time; the shared
[active-study ledger](../phase4/ledger.json) retains that broader total and the
final explicit session closure. The session is closed at 13,636.833 charged LM-study seconds (3.788 hours) out of the 24-hour cap, including preparation and review. No failed/censored work was removed.

Compact per-attempt JSON reports are in [results](results/). The frozen
[analysis](analysis.json) retains every selected endpoint and all censored costs.
Its generic incomplete/censored decision label must be read alongside the
explicit requirement failures above. [Scientific figures](figures/README.md)
show all three seeds against bytes, training targets, FLOPs and elapsed time;
the frozen runner's original SVGs are also retained. Ignored local
artifacts under `.phase5/runs/` retain exact source snapshots, round logs,
complete checkpoints and probe traces. The [evidence index](evidence_index.json)
verifies hashes; [independent checks](review_checks.py) and
[review](REVIEW.md) assess numerical/accounting claims separately.

This is a small three-seed descriptive screen on one model, corpus, mask and
CPU backend. Its engineering margins are not a powered equivalence guarantee.
An unsuccessful primary screen does not disprove the combination universally;
a narrower finding cannot replace it. No novelty claim, paid-resource approval
or larger experiment follows automatically.

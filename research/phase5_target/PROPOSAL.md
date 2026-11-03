# New bounded study: communication to the same full-model quality

Status: design approved in principle by the parent reviewer on 2026-11-03 under the user's explicit authorization for necessary local follow-up experiments. Implementation review and an immutable source/configuration freeze are required before training. This is a new, separately bounded study; the exhausted historical forty-attempt ledger and both completed studies remain unchanged.

The question remains: can overlapping subnetworks reduce communication to the same full-model quality when combined with infrequent synchronization? C32 is primary, compared with both D8 and D32. C8 is omitted because it is not needed to resolve that primary question. No paid resources, Phase 6, mask/optimizer search, or memory-study expansion is included.

## Audit and choice of design

The original Q is 2.051837249174714 nats per target byte. Original baseline misses were close: D8 seed 3 ended at 2.036910987 after a previous value of 2.059956642; D32 seed 2 ended at 2.064100137; D32 seed 3 ended at 2.049687978 after 2.071118496. Two consecutive scheduled values at or below Q are required. The matched-compute follow-up's C32 runs reached Q in all three seeds, but the retained baseline misses prevented a complete primary comparison.

Only final historical checkpoints remain. In particular, first-Q checkpoints were deliberately deleted during those studies, so their exact held-out quality cannot now be evaluated without reproducing them. Original D checkpoints bind source `58304d7` and the original schedule. Its unmodified cosine rises again after step 2,048. Loading those checkpoints with a changed floor schedule/source is rejected by the exact-source loader; silently overriding that guard would misrepresent provenance. A separately audited checkpoint migration could be legitimate, but is unnecessary here and is not authorized by this protocol.

Three fresh deterministic reruns of the missing baseline settings with a floor extension would be the smallest way to fill the historical table. That would still mix previously observed seeds, different historical schedules and endpoint-selection policies, and would not supply the combined first-Q models for a like-for-like endpoint quality safeguard. It could support a narrow exploratory repair, not a clean new paired result.

Choose **nine fresh runs**, D8/D32/C32 at new paired seeds **4, 5, 6**, with a common compute-based schedule and monitor grid. This avoids source-crossloading and asymmetric post-hoc treatment of only the missing baselines. Earlier measured timings suggest roughly 1.8 hours of training-plus-monitor time if every run reaches its full cap, before preparation/review and final tests; stopping at Q may use less. This is a projection, not a guarantee of attainment or completion.

## Fixed model, schedule and maximum

Reuse the reviewed CPU FP32 model, fixed four-worker masks and direct worker-process protocol. Each logical local step consumes 1,024 target bytes across four workers. Models, initialization, indexed data order, native AdamW, clipping, preserved local moments, and outer Nesterov parameters remain unchanged. Full D workers execute six blocks; C32 workers execute four. Workers compute sequentially, two CPU threads each, with a separate full six-block evaluator.

Use the established structural FLOP convention: matrix multiply-add counts as two operations; backward is estimated as twice matrix forward; AdamW and aggregation use the frozen approximations. Omitted normalization/activation/softmax/loss/clipping/hash/copy/runtime work remains disclosed. These are estimated training FLOPs, not hardware measurements.

Let **B = 17,894,645,301,248** estimated training FLOPs, the original D32 2,048-step budget. For zero-based next step `s` with arm step cost `F`, learning-rate progress is `p=min(1,(s+1)F/B)`. Peak LR is 0.001; warmup lasts fraction 1/16 of B, followed by cosine decay to 0.0001 at B. **Hold 0.0001 thereafter; do not restart the cosine.** The maximum training allowance is separately **2B = 35,789,290,602,496**. The schedule horizon and stopping cap must not be conflated.

| Arm | FLOPs/step | Interval H | Maximum steps | Maximum rounds | Maximum training FLOPs | Maximum targets |
|---|---:|---:|---:|---:|---:|---:|
| D8 | 8,741,453,056 | 8 | 4,088 | 511 | 35,735,060,092,928 | 4,186,112 |
| D32 | 8,737,619,776 | 32 | 4,096 | 128 | 35,789,290,602,496 | 4,194,304 |
| C32 | 5,893,272,128 | 32 | 6,048 | 189 | 35,642,509,830,144 | 6,193,152 |

Each cap is `H floor(2B/(HF))`, the last full round under the common budget. D8 uses 99.848473% of 2B, D32 100%, and C32 99.589875%. The extra potential combined training data is an explicit trade-off. At the maxima all arms remain within the first epoch; unique segments are 32,704, 32,768 and 48,384 respectively. At actual stopping points, report actual data/compute/rounds rather than substituting these maxima.

Freeze the rotated run order:

1. Seed 4: D8, D32, C32.
2. Seed 5: D32, C32, D8.
3. Seed 6: C32, D8, D32.

There are nine attempt allocations, including any failed attempts, and no tuning or retry allocation. A numerical/protocol failure is retained and cannot be converted into success; stop for review before further execution. A resource/time stop is censored. No outcome permits enlarging the cap or adding attempts.

## Observation and stopping rule

Evaluate only at released boundaries on the fixed grid `H floor(kB/(16HF))` for `k=0…32`. The same desired compute fractions apply to every arm; floor lag is less than one round. There are at most thirty-three monitor evaluations, including initialization. Each uses the unchanged deterministic 131,072-target monitor prefix and full six-block model. Maximum monitor cost is 12,189,117,186,048 estimated forward FLOPs; actual evaluation cost depends on the stopping index and is counted separately.

Exact grids:

- D8: `0,120,248,376,504,632,760,888,1016,1144,1272,1400,1528,1656,1784,1912,2040,2168,2296,2424,2552,2680,2808,2936,3064,3192,3320,3448,3576,3704,3832,3960,4088`.
- D32: `0,128,256,384,512,640,768,896,1024,1152,1280,1408,1536,1664,1792,1920,2048,2176,2304,2432,2560,2688,2816,2944,3072,3200,3328,3456,3584,3712,3840,3968,4096`.
- C32: `0,160,352,544,736,928,1120,1312,1504,1696,1888,2080,2272,2464,2656,2816,3008,3200,3392,3584,3776,3968,4160,4352,4544,4736,4928,5120,5312,5472,5664,5856,6048`.

Stop training immediately after the first two consecutive scheduled monitor values are both at or below the unchanged Q. Save the complete second-evaluation checkpoint and shut down cleanly; do not continue optimizing after success. No interpolation, smoothing, extra validation, test-driven stopping, or easiest-seed substitution. Otherwise stop at the maximum full-round cap. A finite execution that exhausts its allowance is complete as an execution but **right-censored for target attainment**; it cannot pass the primary screen.

Record both (a) costs through the second qualifying evaluation, as in the original contract, and (b) realizable completed-stop costs including its checkpoint/inspection/STOP overhead. Report the analogous last-observation and completed-stop costs for nonattaining runs, clearly censored. Initialization, all prior checkpoints/evaluations, explicit controls, ACKs and scalar messages are charged. Any actual recovery/setup work is charged; there is no training resume allocation. A hard interruption conservatively charges the full step allowance and marks traffic incomplete rather than reconstructing invented counters.

## Quality safeguard and interpretation

The predeclared test selection is the first confirmed-Q checkpoint for each successful run, or the last saved complete monitor checkpoint for a censored/failed run, explicitly incomplete. The parent verifies exact paths/state hashes and records a test gate before any new test access. Evaluate each available selected checkpoint at most once, including censored rows for transparent reporting. No replacement after test failure. Each complete official-test pass has 1,281,920 targets and an estimated forward cost of 3,612,512,092,160 FLOPs, reported separately with test/reload bytes and elapsed time.

The official holdout has already been examined. New seeds and a prospective freeze make this a cleaner local replication, but do not make the corpus/holdout untouched. Report the three paired seed differences on those selected stopping models. Use the unchanged descriptive safeguard `U=mean(d)+1.885618084 sd(d)/sqrt(3) <= 0.02`, with every individual difference `<=0.04`, separately for C32−D8 and C32−D32. Require all selected endpoints to be successful complete target stops and all test evaluations complete/finite to pass. Do not use historical final-model test scores as substitutes for new stopping-model quality.

For each seed, compare C32's measured application bytes through its confirming evaluation with the smaller of that seed's D8 and D32 bytes through their confirming evaluations. The unchanged primary byte rule is median ratio `<=0.80` and every ratio `<1.0`, with both D arms attaining Q in every seed. Apply it under both common evaluation-snapshot accounting and the favorable full-baseline policy that removes baseline snapshot traffic while retaining all combined traffic. Also show every same-interval/individual-D ratio and both completed-stop cost policies. A numerical/protocol failure, incomplete traffic accounting, nonattainment or incomplete quality safeguard cannot pass. If one baseline remains censored, the primary answer is incomplete under this cap; if a measured ratio or quality guard fails, report that concrete failure.

Measured application-protocol traffic excludes unmeasured multiprocessing bootstrap/config/descriptor transfer and physical WAN traffic. No bandwidth, multi-machine throughput or universal communication claim follows. Report training/evaluation/test FLOPs, data exposures/unique segments, elapsed components, sampled resources and all-in application bytes alongside the primary comparison. Do not add a memory success criterion or repeat profiling probes.

## Independent budget and immutable history

Use a new ledger at `research/phase5_target/ledger.json`. Hard limits are **nine LM attempts, six active laptop hours including preparation/review/tests, two hours per attempt including its test reload, and 10 GiB aggregate project RSS**, plus unchanged OS-pressure/sustained-swapping stops. No other experiments run concurrently. Preparation starts conservatively at branch creation time `1793726869` minus 900 seconds, unless an earlier known start requires an earlier timestamp. Close active sessions explicitly. The ledger records failed/censored work and cannot reset on restart.

Bind these historical artifact SHA-256 values in the new freeze and verify them unchanged:

- Closed historical ledger: `4df8c935088e45e99b02adad956aac0d07ab8627137d76f5e4d308cab14e6c40`.
- Original Phase 5 evidence index: `a4b3f14477c3557911f413a2da16b40adffa36ba894908a2ffd85e215c20f266`.
- FLOP-follow-up evidence index: `f4547e752cc8480e2bed036916b21a248a23c879da27c2c87bb0f8cec0920dd1`.
- Original Q artifact: `436359ace8ad423c79e7c0647aa58c3a30ed5ce1be1e804f5eefc3c45c8b43cd`.

Reuse the transport, owned native optimizer and accounting path. Route allocation, finish, reports and the active-study time guard explicitly to the new ledger; do not monkeypatch global paths or touch the historical ledger. Exact-source checkpoint validation remains strict. No cross-source migration or continuation is needed.

Before training, review tests for the B-versus-2B distinction, LR floor, all grid/cap arithmetic, paired native/process behavior, first-two-crossing stop/checkpoint identity, no post-stop training, nonattainment/failure accounting, all ledger limits, historical-ledger immutability and once-only test gates. Freeze source, exact configurations, order, Q/data/history hashes and analysis rules after those checks. The finite study may answer positively, negatively or inconclusively; none of those outcomes changes its bounds.

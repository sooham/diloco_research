# Phase 5 independent review

Status: implementation and completed bounded local study independently reviewed. Phase 5 is complete; the primary feasibility screen did not pass. No Phase 6 or paid experiment is authorized.

The parent reviewed the GPT-6 Astra xhigh implementer's numerical reference, real process runtime, framing, checkpoint validation, resource monitor, budget gates and analysis code. Reviewed source is `58304d7`; the pre-experiment gate is recorded in `implementation_gate.json`.

## Verification before experiments

- Independently ran all 34 training/process tests under the pinned Python 3.12 environment. Native state matches exactly for R, O, C1, C8, D8, A32 and concurrent C32/D32, including two primary-arm rounds and native optimizer state.
- Independently ran all 26 original protocol tests under their recorded system Python 3.14.6. Running that runtime-bound fixture under Python 3.12 fails its runtime identity comparison as designed; no fixture was regenerated.
- Checked independent payload arithmetic: full D 29,736,960 bytes/round, half-coverage C 17,047,552, three-quarter C 23,392,256, full snapshot 4,956,160.
- Verified repeated snapshots, complete checkpoint continuation, malformed chunks, duplicate/conflicting messages and worker-loss failure without partial release. `git diff --check` passed.

## Rework completed

The implementer addressed review findings before training: malformed chunk lengths are rejected before acknowledgment; duplicate caches have round/evaluation lifetimes; current inspection replies and final STOP commands count; checkpoint boundaries, full state hashes and dataset identity are validated; hard-killed attempts fail closed and retain a conservative consumed-step charge; incomplete resumed accounting cannot become complete merely by finishing; memory monitoring includes coordinator, evaluator and all workers; source, target and allocated settings are guarded; failed test evaluations cannot pass quality checks; the compute-matched budget is frozen before confirmation.

C1 explicitly uses local Adam plus the outer update, rather than branching only on synchronization interval. The coordinator does not aggregate model tensors. Parameter identity and local Adam moments survive synchronization.

## Measurement limits accepted before outcomes

Exact bytes refer to schema-2 application-protocol writes, including its initialization, headers, acknowledgments, scalar norms, barriers, inspection, checkpoint controls and evaluation transfers. Python multiprocessing bootstrap/configuration/descriptor traffic is unmeasured setup IPC, separately disclosed. No physical-network or deployment-total claim is supported. Startup time and process memory are charged.

The actual transport fails the run on an invalid frame; the earlier simulator can reject and wait for a valid replacement. This stricter failure policy never supplies an invalid contribution or publishes a partial round.

Concurrent probes sample native allocation events during selected phases and observe serialization buffers. They do not cover every inner step, so the joint peak-live-memory criterion is not established by this instrumentation. Persistent state arithmetic and sampled RSS are reported separately.

## Resource and tuning gate

Attempts 18–20 completed with matching frozen source hashes and normal OS memory pressure. Resource C32 used exactly 17,047,552 training payload bytes and one 4,956,160-byte snapshot; sampled aggregate RSS peaked at 1,941,028,864 bytes. The parent independently recomputed mean tune losses at steps 128/256: 2.6861927919089794 for LR 0.0003 and 2.6323645375669003 for LR 0.001. The latter is selected by the predeclared rule, despite its slightly worse final-only tuning loss. Original Q SHA-256 is unchanged. `freeze.json` binds C LR 0.001, all comparator rates, data/source hashes, confirmation order and the 12,069,421,318,144-FLOP secondary budget before confirmation or official test access.

## Final evidence review

The independent stdlib checker recomputed all 21 completed reports' source/data identity, payload arithmetic, cumulative evaluation accounting, resource limits and checkpoint boundary hashes. It independently reproduced all four paired held-out quality comparisons and the available common/favorable byte ratios from raw reports. All 18 selected endpoint tests completed once; two concurrent probes remain explicitly censored. The full allocated matrix contains 23 Phase 5 LM attempts, bringing the shared study to 34 of 40 LM attempts, plus the earlier six residual attempts. The optional higher-overlap diagnosis was not triggered because C8 reached Q in all three seeds.

C32 reached Q in one of three seeds. Its one-sided paired quality upper bounds against D8 and D32 were 0.061644 and 0.036583 nats/target byte, both above the frozen 0.02 margin; seed 2 also exceeded the 0.04 individual guard against D8. C8 reached Q in all three seeds, but failed the quality bound against D8 (0.033041), and seed 1 used 2.557 times the best attaining full baseline's bytes to Q. C8 passed the quality bound against D32 (0.018732), which does not replace the requirement to pass both comparators. The frozen analysis helper's generic incomplete/censored label is interpreted alongside these concrete failed requirements, not as an absence of results.

The only complete three-seed target-cost comparison is C8 versus OSP: median byte ratio 0.145932, with more training targets required. This narrower result does not establish the central DiLoCo comparison. Missing target attainments are not replaced with endpoint costs or omitted seeds. The report separately shows all available seed pairs, compute/data/time trade-offs and held-out results.

Both profiled concurrent LM probes stopped at OS memory-pressure warnings before releasing a round. Their incomplete counters remain lower bounds. The pressure-triggering sample is absent from the retained series because the guard raises before copying it; the recorded failure reason preserves the signal. No retry, relaxed limit or successful full concurrent-LM parity/memory claim is substituted. All 18 selected tests subsequently completed normally. No GPU or paid infrastructure was used.

The training source remains frozen at `58304d7`. Scientific plots are generated separately from saved JSON with an isolated plotting environment; they do not rerun training or change the training lock. This is a completed small local feasibility study with an unsuccessful primary screen, not evidence that the idea can never work.

Final integrity verification passed all 50 indexed artifacts and all 23 attempts, including retained source snapshots, worker checkpoint files, round logs and saved profiler traces. All four scientific plots were visually inspected. All 18 test reports match the pre-test selected checkpoint hashes and the frozen full-test manifest (1,281,920 target bytes). The active study session is closed at 13,636.833 charged LM-study seconds (3.788 hours), within the 24-hour cap.

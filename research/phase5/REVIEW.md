# Phase 5 independent review

Status: implementation, resource check and two allocated tuning trials reviewed; frozen confirmation matrix approved. Results review is pending. Phase 5 is not yet complete.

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

## Outstanding result review

Review the resource run and both tuning trials; freeze the chosen C rate without changing Q; verify paired confirmation, ablations, conditional diagnosis and concurrent probes within the original caps; inspect selected held-out test results, censoring, common/favorable byte policies and compute/data/time trade-offs; reproduce final evidence and close the study session. No Phase 6 or paid work follows automatically.

## Resource and tuning gate

Attempts 18–20 completed with matching frozen source hashes and normal OS memory pressure. Resource C32 used exactly 17,047,552 training payload bytes and one 4,956,160-byte snapshot; sampled aggregate RSS peaked at 1,941,028,864 bytes. The parent independently recomputed mean tune losses at steps 128/256: 2.6861927919089794 for LR 0.0003 and 2.6323645375669003 for LR 0.001. The latter is selected by the predeclared rule, despite its slightly worse final-only tuning loss. Original Q SHA-256 is unchanged. `freeze.json` binds C LR 0.001, all comparator rates, data/source hashes, confirmation order and the 12,069,421,318,144-FLOP secondary budget before confirmation or official test access.

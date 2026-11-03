# Phase 3 independent review

Status: accepted for the bounded synthetic protocol gate. Implementation was delegated to GPT-6 Astra at extra-high effort; the parent agent reviewed checkpoints, requested revisions, and independently ran the final verification. Phase 4 has not started.

## What was checked

The standard-library simulator implements fixed ownership, named initialization, holder-normalized FP32 deltas, the specified outer Nesterov recurrence, and prepare/install/release transitions. Tests cover singleton, two-holder and all-holder components, multiple chunks, aliases, failure handling, released snapshots, message accounting, owned array storage, and exact synthetic checkpoint continuation.

Independent Fraction oracles check the first two rounds and coverage-one equivalence to full DiLoCo. A separate reviewer calculation with initial x=[10,20] and mean delta=[2,2] gives x1=[7.34,17.34], b1=[2,2], x2=[3.546,13.546], b2=[3.8,3.8]; the FP32 implementation agrees within the specified tolerance. The H=1 SGD identity and Adam counterexample correctly have different conclusions.

The successful frozen example has 72 training payload bytes per round: `2*4*(3*(2-1)+2*(4-1)+1*(1-1))`. Two rounds and one unique-tensor snapshot give 168 tensor payload bytes. Including prefixes, headers, controls and acknowledgements gives 50,185 modeled application bytes across 92 frames. Tests independently parse captured raw frames and reconstruct saved wire fixtures. These tiny metadata-heavy totals are not evidence of communication savings.

## Revisions required and verified

- Invalid envelopes now reject/log without supplying an expected update; a later valid message can complete the slot, otherwise the simulated deadline aborts.
- Duplicate tracking retains digests rather than redundant payload copies. The transport inbox and named worker-array inventory are reported separately.
- Manifest provenance uses actual source hashes rather than a placeholder.
- FP32 arithmetic overflow fails explicitly without publishing a new round.
- Conflicting duplicate control messages and acknowledgements abort, with regression tests.
- Snapshot payloads are checked against released tensor hashes, not merely mutable worker values.
- Malformed checkpoint byte lengths now produce ProtocolError; round and transport-counter metadata receive strict integer checks. The reviewer reproduced the original malformed-length failure independently.

## Verification

Run from the repository root on CPython 3.14.6:

```sh
python3 -m unittest discover -s tests -v
python3 -m osp_diloco.scenarios
```

The parent reviewer ran all 26 tests successfully and independently reproduced the frozen trace and wire fixtures (50,185 bytes). Source fingerprints and runtime are recorded in the artifacts. Exact fixtures intentionally require their recorded runtime/source; changes require inspection before regeneration.

## Limits carried forward

This is a synchronous, single-process simulator with an in-memory fault injector and fixed simulated deadline. Control validation uses the simulator's knowledge of expected messages. Installation stages candidates; complete release publishes them within the simulator. It does not implement distributed atomicity, arbitrary asynchronous scheduling, crash recovery, Byzantine protection or physical networking.

The 20P/28P numeric-array inventory excludes interpreter overhead, serialization, transport queues, scratch and evaluator storage. It is not RSS or a measured training memory reduction. Synthetic counters and sentinel Adam moments are not a real optimizer/RNG/data-loader integration test. The checkpoint is a canonical complete-state bundle, not a crash-safe distributed filesystem implementation.

No model training, convergence, quality-preservation, throughput or communication-savings claim follows from this phase. No dependencies were installed and no paid resources were provisioned. Phase 4 must establish actual tiny-model baselines and native optimizer correctness before Phase 5 integrates the combined method.

# Phase 3 handoff: validate the protocol without training

This is a future implementation plan, not permission to skip the Phase 2 review gate. Phase 3 uses small arrays and supplied synthetic updates only. No model, dataset, autograd, package installation, network service or paid resource is needed. Python's standard library can implement the first harness (`unittest`, `json`, `hashlib`, lists and fixed arithmetic); choose a different existing tool only if it reduces work. Proposed paths below do not yet exist.

Use exact rational arithmetic for the small algebraic oracle where possible, then an explicitly rounded FP32 path. Exact ownership/manifest/round/hash invariants are not relaxed by a numerical tolerance. Mathematical FP32 equivalence checks use elementwise `abs(actual-reference) <= 1e-6 + 1e-5*abs(reference)` on bounded test values; same-input deterministic trace/hash checks remain exact. A tolerance failure must be diagnosed, not resolved by automatically widening it.

## Tasks in dependency order

| Task | Scope and proposed files | Acceptance and verification |
|---|---|---|
| 1. Fixed ownership and named state | `src/osp_diloco/manifest.py`, `tests/test_manifest.py` | Exact C=1/2 and C=3/4 row/holder counts; shared and tied parameters counted once; uncovered or mismatched tensors rejected. Generate tiny values by global name and show that holders agree regardless of construction order. |
| 2. One complete successful round | `src/osp_diloco/protocol.py`, `tests/test_round.py` | Four worker states, chunked deltas, holder mean and exact Nesterov first/second-round values match a separate hand-computed oracle; singleton and no-momentum weight-average cases pass. Verify sign by checking that an inner endpoint below the reference moves the outer result in the expected direction. |
| 3. Commit and adverse delivery | Extend `protocol.py`; `tests/test_messages.py` | Permute arrival order, delay and duplicate messages without changing the deterministic outcome. Conflicting duplicates, malformed/old/future updates, a missing worker, timeout, partial install and coordinator failure never produce an incomplete released model. No ownership repair or reduced-worker fallback. |
| 4. Snapshot, counters and storage | `src/osp_diloco/accounting.py`, `tests/test_accounting.py` | Assemble each unique released tensor once and reject mixed-round assembly. Toy payload counters match `2*b*sum(c_j-1)` plus explicit headers/control and evaluator traffic. Enumerate per-worker buffers and demonstrate that no full union/zero-padded vector is stored; record actual buffer reuse rather than assuming it. |
| 5. Algorithm limits and persistence | `tests/test_limits.py`, `tests/test_state.py` | Coverage-one combined matches full DiLoCo for identical synthetic local endpoints across multiple rounds. H=1 pure-SGD/no-outer-momentum identity passes; an unequal-gradient scalar Adam example demonstrates H=1 local-Adam non-equivalence to synchronized-gradient Adam. Sentinel local moments survive parameter resets unchanged. A complete synthetic boundary state serializes/restores exactly; partial manifests are rejected. |

Each task should remain a small change, with a review checkpoint after tasks 2 and 4. Do not add a generalized distributed runtime, mask optimizer, scheduler, failure recovery service or benchmark framework. The reference oracle may use a central full tiny array **in the test process**; the simulated workers must satisfy owned-only storage. Test-only oracle memory must never become an unreported training implementation dependency.

Proposed verification command once these tests exist:

```sh
python3 -m unittest discover -s tests -v
```

This is a planned command, not a report that tests have run. Store deterministic scenario inputs and a compact output trace with each worker's round, component values, state hash, sent-byte count and final disposition. Expected failures are successful tests only when they terminate explicitly without publishing an invalid snapshot.

## Phase 3 exit evidence

- All five task acceptance criteria pass; fixtures include singleton/two-holder/all-holder components and more than one chunk.
- A reviewer can derive a two-round result and byte count by hand and match the trace; critical tests use an independent oracle rather than call the production update function twice.
- The implementation reports its limits honestly: no convergence test, process networking, real optimizer-state integration or performance evidence has occurred.

## What remains for Phases 4 and 5

Phase 4 introduces actual model construction and native AdamW, verifies the synchronous full/OSP baselines and full DiLoCo, and proves that real owned-only parameter/moment/reference storage, clipping and saving/resuming match the protocol. Actual optimizer state counters and parameter identity need tests there; Phase 3 sentinels do not prove PyTorch integration. Pin the dataset/runtime, freeze preprocessing and run the bounded residual/resource/baseline stages of [EXPERIMENTS.md](EXPERIMENTS.md).

Phase 5 integrates local AdamW plus holder outer updates, records actual tensor/scratch peaks and serialized message counts, then verifies separate worker processes against the reference. Freeze the quality target before combined-method quality is viewed, run the bounded paired matrix, and produce the local result table with censoring, trade-offs and limits. Direct multi-machine behavior remains unmeasured until such a run actually occurs. Neither phase authorizes GPU rental.

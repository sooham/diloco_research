# Phase 3: deterministic array protocol

This implementation exercises the [accepted protocol](../phase2/PROTOCOL.md) using supplied synthetic endpoints. It has no model, gradients, native optimizer, dataset or network service. Passing these checks establishes behavior in this simulator; it does not answer the research question about communication at comparable model quality. The [independent review](REVIEW.md) accepts this bounded Phase 3 gate; Phase 4 has not started.

Run from the repository root, without installing anything:

```sh
python3 -m unittest discover -s tests -v
python3 -m osp_diloco.scenarios
```

The second command reproduces [inputs.json](inputs.json) and compares the result with [trace.json](trace.json) and [wire_fixtures.json](wire_fixtures.json). Use `--write` only after reviewing an intentional implementation/schema change; it updates those files and a separate, nondeterministic [resource diagnostic](resources.json). The checked artifacts record CPython 3.14.6. The trace includes runtime and exact source hashes, so changing the runtime/source requires reviewing and regenerating it. Checkpoint restore requires the recorded runtime/source; cross-version compatibility is not claimed.

## Implementation and checks

| Handoff requirement | Implementation | Evidence |
|---|---|---|
| Fixed ownership, global names, ties | [manifest.py](../../osp_diloco/manifest.py) | Exact cyclic C=1/2, C=3/4 and full coverage masks; unique parameter counts; named initialization independent of construction order; invalid ownership/shapes rejected |
| Holder-only state and outer update | [protocol.py](../../osp_diloco/protocol.py) | Fraction oracle for two rounds; singleton/sign/endpoint-average cases; exact FP32 holder agreement |
| Delivery and commit failures | [test_messages.py](../../tests/test_messages.py) | Reordering, duplicate acknowledgements, invalid-then-valid messages, finite corrupt mean, missing messages, timeout, partial install and coordinator/worker failure |
| Snapshot, bytes and buffers | [accounting.py](../../osp_diloco/accounting.py), [test_accounting.py](../../tests/test_accounting.py) | Unique released reference assembly, tied aliases, corrupt/mixed snapshot rejection, independent raw-frame length sums, actual array buffer inventory |
| Algorithm limits and persistence | [test_limits.py](../../tests/test_limits.py), [persistence.py](../../osp_diloco/persistence.py) | Independent four-round full-DiLoCo oracle at coverage one; restricted SGD identity; Adam counterexample; moment/parameter-object sentinels; bit-exact complete-state restore and continuation |

The harness is a synchronous, single-process event driver. Its four `Worker` objects hold only owned tensors. The driver has access to all workers for orchestration and validation; the coordinator's *modeled* messages contain hashes and identifiers, never model values. Control validation compares decoded metadata with the expected simulator event. This is not an independently deployed coordinator or distributed consensus implementation.

Named parameters use fresh `random.Random` instances seeded by the big-endian integer SHA-256 of canonical JSON `[seed, name]`. Normal weights use `Random.gauss(0, 0.02)`; initializer roles `one` and `zero` represent norm scales and biases. An alias resolves directly to one canonical parameter; worker dictionaries never allocate duplicate alias state. Named initialization is runtime-pinned. The hand-computable scenario deliberately initializes all toy components to one; it is not a model initializer configuration.

Each tensor is one component. The manifest stores the ordered tensor shapes, masks, holder/reducer IDs, aliases, initialization/data seeds, H, outer settings, synthetic inner-settings declaration, FP32 dtype, frozen byte schema and actual source fingerprint. Its SHA-256 is also the configuration identity. Each component's reducer is its lowest holder ID. The chunk limit is 1 MiB; the fixture uses 8 bytes to exercise multiple chunks without large allocations.

All scalar arithmetic in the reduction and Nesterov recurrence is explicitly rounded through `struct` FP32 operations. Holder contributions accumulate in ascending worker-ID order. The independent Fraction tests use bounded values and the accepted `1e-6 + 1e-5*abs(reference)` tolerance. Exact repeated traces, ownership, state hashes, aliases and same-arithmetic agreement use exact comparisons. Overflows/nonfinite values stop the affected run.

## Delivery and round boundaries

`begin → reduce → prepare → install → release` exposes the phase boundaries for tests. Reducers receive serialized frames and decode the payload; shared Python arrays do not substitute for delivery. The transport temporarily queues a single component/chunk's out-of-order frames; arithmetic consumes one sender's chunk at a time. Duplicate tracking keeps frame hashes. Sent tensor frames are discarded; the event log retains only metadata and byte counts.

Invalid framing, run/manifest/round/sender/recipient/component/chunk/shape/dtype fields and nonfinite payloads are rejected and logged without satisfying an expected slot. A later valid frame can still complete it. Identical accepted updates receive identical ACKs and apply once; conflicting duplicates abort, including controls and ACKs. Missing valid updates/controls/ACKs abort at simulated tick 10. Delay tests advance the explicit clock below that deadline and permute deliveries. Arbitrary asynchronous scheduling, real timers, retransmission policies and network queues are not implemented.

`install` records installation of already staged candidates. Old `x,b` remain intact. Release deliveries are validated for all workers before this single-process simulator atomically publishes the complete release record and copies candidates into `x,b`. Missing release delivery or partial installation never exposes a new released snapshot. This models the specified fail-stop contract, not real atomic distributed publication. A failed run cannot resume in place.

Snapshot requests pause further rounds, stream each unique tensor from its designated holder's committed `x`, check its hash against the complete release record and preserve aliases. Only the separate evaluator object assembles the union. Evaluation-completion controls end the pause. The simulator does not run model evaluation.

## Frozen wire convention

[wire.py](../../osp_diloco/wire.py) implements the eight-byte unsigned big-endian header length, canonical ASCII-escaped UTF-8 JSON header and little-endian FP32 payload. Header keys are exactly the protocol envelope fields plus `recipient_id` and `metadata`. Hashes are lowercase SHA-256. Noncanonical JSON, extra keys, bad lengths and unknown phases are rejected.

Tensor phases are `DELTA`, `MEAN`, `SNAPSHOT`; their metadata is empty. Controls have no payload, component `""`, chunk `-1`, holder count `0`, shape `[]`, dtype `"none"`. Their metadata keys are frozen:

| Phase | Metadata |
|---|---|
| INIT / PREPARED / INSTALLED | `hashes`: owned canonical names to `x,b` hashes |
| ACK | `message_hash`: SHA-256 of the entire acknowledged frame |
| COMMIT | `candidates`: all agreed component `x,b` hashes |
| RELEASE | `candidates`, `workers`: all four worker IDs |
| SNAPSHOT_REQUEST | `release_hash`, `component` |
| EVALUATION_DONE | `release_hash` |

Every actual simulated send is charged once at its originating endpoint, including lost sends, duplicates and ACKs. Each accepted tensor delivery is acknowledged; ACKs themselves are not recursively acknowledged. Barrier controls are acknowledged by their subsequent prescribed barrier transition. All workers independently receive the same local manifest, so there is no invented manifest-transfer payload. INIT hash controls are counted; independently initialized tensor payload is zero. The saved fixtures include one concrete prefix/header/payload representation for every phase and can reconstruct the exact encoded bytes.

## Hand-checkable result

The six unique scalar parameters are `pair[3]` (holders 0,2), `shared[2]` (all four), and `single[1]` (holder 3). `tied` aliases `shared`. Thus P=6, P_shared=2 and P_i=[5,2,5,3]. This unequal tiny fixture is an array edge case, not a replacement for the fixed cyclic six-block experiment masks.

The mean deltas each round are pair=[0.2,0.4,0.6], shared=[0.25,0.5], single=[0.4]. Starting with x=1,b=0, exact arithmetic gives `x1=1−1.33*d`, `b1=d`, `b2=1.9*d`, `x2=1−3.227*d`. The rounded FP32 trace matches these independent values within the stated tolerance:

| Component | Exact round-2 x | Exact round-2 b |
|---|---|---|
| pair | [0.3546, −0.2908, −0.9362] | [0.38, 0.76, 1.14] |
| shared | [0.19325, −0.6135] | [0.475, 0.95] |
| single | [−0.2908] | [0.76] |

Each round sends `2*4*(3*(2−1)+2*(4−1)+1*(1−1))=72` training tensor bytes. One snapshot adds `4*6=24` bytes. Exact schema-v1 totals for the successful fixture are:

| Traffic | Frames | Application bytes |
|---|---:|---:|
| INIT | 4 | 2,595 |
| DELTA, both rounds | 10 | 3,764 |
| MEAN, both rounds | 10 | 3,754 |
| ACK, including snapshot | 24 | 10,600 |
| PREPARED | 8 | 5,222 |
| COMMIT | 8 | 6,760 |
| INSTALLED | 8 | 5,230 |
| RELEASE | 8 | 6,928 |
| SNAPSHOT_REQUEST | 3 | 1,450 |
| SNAPSHOT | 4 | 1,552 |
| EVALUATION_DONE | 5 | 2,330 |
| **Total** | **92** | **50,185** |

Equivalently: startup 2,595 + two rounds at 20,229 + snapshot/evaluation controls 7,132. Tensor payload is 168 bytes; framing/headers/control account for 50,017. These unusually metadata-heavy toy numbers verify accounting, not communication savings. Worker totals and the three expected-failure traces are retained separately; failures are not included in this successful-run total. No physical wire bytes are measured.

## Storage and persistence limits

The actual `array('f')` allocations expose five persistent arrays `w,x,a,v,b` (20P_i bytes). Beginning a synthetic round adds `d,next_b` (28P_i total); `w` is reused for the candidate and preserves its object identity. `x` never aliases `w`. After release the transient dictionaries are cleared. No gradient, activation or optimizer scratch exists because no optimizer/model runs. The external supplied endpoints and centralized test-only rational oracles are simulator/test inputs, not owned worker tensors.

The inventory reports numeric storage and shallow Python array-object sizes separately. Its transport number is the maximum observed **single** delivery batch or delta inbox, not a combined allocation peak: current frames, decoded tuples, hash/JSON objects and serialization copies also consume memory. A reducer has a chunk-sized mean array and a decoded incoming chunk. Python dictionaries/events, initialization temporaries, evaluator union storage and checkpoint serialization add further process memory. These costs are not bounded by 28P_i. The resource diagnostic records actual peak process RSS for the one-process artifact run; it cannot separate training workers/evaluator and does not measure total unified-memory peak. Accelerator allocations are zero.

The checkpoint is a canonical in-memory bundle of four named synthetic worker files with file hashes, complete manifest/release record, FP32 bit patterns, local moment sentinels/counters, synthetic data/RNG/scheduler cursors and accounting. Missing files, mixed rounds, invalid state and partial boundaries are rejected. Local serialization is recorded as disk-sized bytes and zero network bytes; tests do not implement durable multi-file disk writes. Restoring a valid bundle and continuing gives the exact uninterrupted trace. Native optimizer state identity, real RNG/data streams, crash durability and real training resume remain Phase 4 work.

No convergence, full-model quality, measured communication reduction, measured training-memory saving, distributed throughput or research novelty is established here. No package installation, dataset download, training, network service or paid resource was used.

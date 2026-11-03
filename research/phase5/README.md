# Phase 5: combine and test locally

Status: complete and independently reviewed. Combining smaller updates with synchronization every 32
local steps (C32) did not pass the frozen quality and target-attainment rules.
Synchronizing every 8 steps (C8) also failed one required quality comparison and
did not beat the cheaper full DiLoCo baseline in the available seed-1 pair.
C8 used much less communication than standard OSP to reach Q, with more
training data and higher final test loss. Both concurrent profiling probes
were resource-censored; no memory-saving result is established.

See [measured results](RESULTS.md), [analysis](analysis.json) and
[independent review](REVIEW.md). C selected learning rate 0.001 by the frozen
two-evaluation rule. The quality target remains **2.051837249174714 nats per
target byte**. The [Phase 2 contract](../phase2/EXPERIMENTS.md) defines the matrix
and decision rules. This phase tests feasibility, not research novelty.

The native reference now supports C1/C8/C32 and A32. C1 explicitly uses local
AdamW and the outer update; it is not synchronous OSP. Actual IPC runs use four
owned-only worker processes, a metadata-only coordinator and a separate full
evaluator. Worker pairs communicate directly through Unix stream socketpairs.
The coordinator receives hashes, scalar losses, timings and file metadata; it
never receives model tensors or optimizer moments. First/last blocks and all
input/output components remain shared, with fixed interior masks.

All arms use [processes.py](../../osp_training/processes.py) and the same
[schema-2 framing](../../osp_training/messages.py). Main-screen workers compute
sequentially while staying in separate processes. The two allocated resource
probes compute concurrently with two PyTorch CPU threads per worker. The
evaluator operates while workers are paused. These are single-host CPU
observations, not distributed throughput or WAN measurements.

## Correctness and accounting

The deterministic reference and direct worker implementation agree exactly on
released full native state hashes, including Adam moments/counters. Reduction
uses stable holder order, reference-minus-local deltas and the specified outer
Nesterov recurrence. Synchronous R/O average gradients first and exchange scalar
norm contributions so all holders apply one unique-global-gradient clipping
factor. Parameters are copied in place; local Adam moments persist.

Each tensor payload is at most 1 MiB. Reducers decode one incoming contribution
at a time. Frames use an eight-byte big-endian length, canonical JSON metadata,
FP32 little-endian payloads and SHA-256 digests. Identical tensor duplicates are
acknowledged without reapplication; conflicting duplicates or invalid frames
fail the affected process/run. There are no automated retries, membership
changes, injected network delay or quorum recovery. Compared with the Phase 3
simulator's reject-and-wait event fixture, this transport takes the stricter
fail-stop path on invalid frames; it never counts an invalid contribution.

PREPARED/COMMIT/INSTALLED/RELEASE form the boundary. Evaluation and the next local
round require a complete coordinator release. A failed or partial round cannot
publish a new model. Checkpoints preserve each worker's owned weights,
references, momentum, native Adam state/counters, data cursor and RNG, with
hashed files and a durable complete marker. Loads check exact source/runtime,
data hash, configuration, native state shapes/settings, release hashes and the
complete state hash before continuing.

Sender counters record actual bytes written to every protocol socket, including
partial writes, headers, ACKs, controls, scalar norms, inspection responses,
checkpoints and snapshot/evaluation traffic. The current INSPECTED reply is
added using its exact received serialized size; final STOP commands also count.
Logical tensor bytes, protocol application bytes and local disk I/O stay
separate. Stdlib multiprocessing bootstrap/config/descriptor-transfer bytes are
**unmeasured setup IPC**; reports give canonical manifest length and five
recipients as a reproducible metadata-size indicator, not a measured pickle or
wire size. Startup time and RSS are included. Any positive finding therefore
concerns measured training/evaluation application-protocol communication, not
all host IPC or deployment traffic. Physical network bytes are unmeasured.

Independent payload checks for the 1,239,040-parameter LM are:

| Configuration | Training payload per synchronization |
|---|---:|
| Full D | 29,736,960 bytes |
| C, half interior coverage | 17,047,552 bytes |
| C, three-quarter interior coverage | 23,392,256 bytes |
| Each full-model evaluation snapshot | 4,956,160 bytes |

These numbers exclude headers/control traffic and do not establish bytes-to-Q
savings. A masked worker owns 842,496 parameters, but its 68.0% parameter
fraction is not the same as the 57.3% same-H training-payload ratio. The full
baseline favorable evaluation policy subtracts the complete snapshot/evaluation
protocol category, including snapshot ACKs and requests.

## Resource and failure limits

The original Phase 4 ledger remains authoritative for all attempts and active
time. Preparation, review, tuning, checkpointing, evaluation and failed work are
charged. No resource or tuning budget resets in Phase 5. A background monitor
starts before worker spawning, samples coordinator/all child RSS every 0.5
seconds, checks OS pressure and swapout progression, and enforces the 10 GiB
aggregate project ceiling, two-hour attempt cap and 24-hour active study cap.
RSS sums conservatively double-count shared pages at each sampled instant;
their maximum is not an upper bound on a temporal peak. Total host occupancy
includes unrelated applications; it is not project-owned memory.

The concurrent probes were instrumented for native PyTorch CPU allocator traces
at initialization, the first local round, every reduction and evaluator
snapshots. Both hit OS memory-pressure stops in the first local round, retaining
only initialization and initial-evaluation traces. They released no training
rounds; 32 requested steps were charged to each attempt. The interrupted local
profiler never wrote its trace. No retries or relaxed limits were used. These
trace fragments cannot establish the contract's complete peak-live-tensor
memory criterion or the intended 128-step concurrent LM comparison. Explicit
frame-buffer observations are separate. Profiler overhead is included in probe
RSS/time. No joint communication-and-memory claim follows from parameter counts
or the truncated observations. See the detailed censoring record in RESULTS.md.

Endpoint `socket_wait_seconds` includes blocking while other workers compute
sequentially and send/receive blocking. It is not pure transport latency, and
overlapping endpoint intervals must not be summed as elapsed wall time.

Hard-killed runs can lose live sender counters. Explicit reconciliation fails
such an attempt closed, charges its full step allowance, preserves elapsed time
and disallows resume. It does not reconstruct missing costs. A gracefully
interrupted run may restore a complete boundary, but incomplete communication
accounting stays incomplete and cannot support a savings claim. Source checks
remain strict; old Phase 4 calibration checkpoints require their original
revision as documented in [Phase 4](../phase4/README.md).

## Commands and artifacts

Use the existing `.venv` and dependency lock. No additional package or paid
resource is required.

```sh
.venv/bin/python -m unittest discover -s tests_training -v
.venv/bin/python -m osp_training.phase5 --stage resource --arm C32 --steps 32
.venv/bin/python -m osp_training.phase5 --stage tuning --arm C8 --steps 256 --lr .0003
.venv/bin/python -m osp_training.phase5 --stage tuning --arm C8 --steps 256 --lr .001
```

The implementation gate must contain the reviewed exact source/runtime.
`study.freeze()` then selects C's rate using the two tune evaluations at
128/256, preserves baseline rates, freezes the numeric compute budget and
records confirmation order before confirmation begins. C32 is primary and C8
secondary. No target, masks, tolerance or synchronization intervals are changed
in response to outcomes.

```sh
.venv/bin/python -m osp_training.phase5 --stage confirmation --arm C32 --steps 2048 --seed 1 --lr .001
.venv/bin/python -m osp_training.phase5 --stage probe --arm D32 --steps 128 --seed 1 --lr .001 --concurrent
.venv/bin/python -m osp_training.final_test --prepare
.venv/bin/python -m osp_training.final_test --id ATTEMPT_ID
.venv/bin/python -m osp_training.analysis
.venv/bin/python -m osp_training.run --close-session
```

Use the actual frozen C rate in commands. Official test preparation is separately
gated by the source/configuration freeze, retains the pinned WikiText revision,
attribution/license and file/UTF-8 hashes, and leaves the training/validation
manifest unchanged. The test helper marks an evaluation before starting and
rejects repeats; it uses only the preselected endpoint. Failed or incomplete test
rows cannot pass the quality screen.

Compact reports are under `results/`. Ignored `.phase5/runs/` stores complete
checkpoints, exact per-attempt source snapshots, round logs and probe traces.
`analysis.json` retains all paired outcomes, censored costs, common/favorable
byte screens, narrower D comparisons, OSP comparisons and compute-matched
evaluations. Its generic `incomplete or censored screen` label does not erase
the concrete quality/target failures explained in RESULTS.md. The report shows
every seed even where the frozen helper returns after the first censored pair.
Four frozen-runner SVGs and separately rendered [scientific figures](figures/README.md)
expose loss versus measured protocol bytes, training targets, estimated FLOPs
and elapsed time. Test/reload time is separate from training-attempt time;
monitor bytes/time-to-Q stop at the confirming second evaluation.

Check compact and retained-local evidence with:

```sh
python3 research/phase5/review_checks.py
python3 research/phase5/evidence.py --local
```

# Research project phases

## Project context

The central research question is: **In DiLoCo-style infrequent synchronization, can overlapping subnetworks reduce total communication needed while preserving model quality?**

In simple terms: **OSP means smaller updates. DiLoCo means less frequent updates. Can we combine them without losing model quality?** Start with fixed workers and coordinated synchronization; establish feasibility before expanding the systems scope.

Source conversation: https://chatgpt.com/share/6ae931a1-fd9c-83e9-977f-59344a6d3ace

The specific contribution and novelty remain to be established through literature review. The earlier conversation is context, not independently verified evidence.

## Working principles

Future experiment ideas and their priorities are tracked in [EXPERIMENT_BACKLOG.md](EXPERIMENT_BACKLOG.md). The backlog does not authorize runs or bypass the phase gates below.

- Work through the phases sequentially, completing and reviewing each phase before opening the next.
- Treat each phase as an evidence gate: continue, narrow the scope, revise, or stop based on its results.
- Rent GPUs only after the research question, protocol, implementation, and experiment pipeline pass local validation.
- Never keep rented GPUs running while designing, debugging unrelated code, or analyzing results.
- Local testing cannot eliminate GPU-specific bugs or establish large-model performance. Reserve a small, separately capped GPU pilot before the main experiments.
- No paid provisioning is authorized by this plan. For the later Phase 6 pilot package, the user personally manages rental costs; a monetary-cap approval is not a preparation blocker. Historical study caps remain unchanged.

## Phase 1 — Establish the research gap

Read the OSP paper and supplementary material, verify their assumptions, and review the closest decentralized and heterogeneous submodel-training work.

- Separate established results from claims in the earlier conversation.
- Identify which problems remain unresolved.
- Select **one primary systems contribution**; asynchronous synchronization, ownership under churn, and checkpointing should not all become separate research projects.

**Deliverable:** A concise literature comparison and focused research question.

**Exit gate:** We can explain what is new, which prior work is closest, and what result would disprove our hypothesis.

**Paid GPU use:** None.

## Phase 2 — Define the protocol and experiment contract

Specify the proposed mechanism before building it: parameter ownership, update handling, versioning, optimizer-state treatment, and the failure assumptions relevant to the chosen contribution.

- Define correctness properties and acceptable failure behavior.
- Choose baselines and fair comparison rules, including compute, data, and training-quality accounting.
- Define metrics, success thresholds, experiment sizes, and stop conditions.

**Deliverable:** A short technical specification and evaluation plan.

**Exit gate:** Every intended research claim maps to a concrete experiment; optional features are explicitly deferred.

**Paid GPU use:** None.

## Phase 3 — Validate the protocol without model training

Build a minimal deterministic test harness using small arrays or synthetic updates. Exercise normal operation and relevant edge cases such as delayed messages, duplicate updates, worker departures, and partial commits. The Phase 2 contract requires fail-stop behavior; only complete synthetic boundary states can be restored.

**Deliverable:** An executable protocol prototype with reproducible scenarios and correctness checks.

**Exit gate:** The specified invariants hold, and known failure cases either recover correctly or stop explicitly. This phase establishes protocol behavior—not convergence.

**Paid GPU use:** None.

## Phase 4 — Establish tiny-model training baselines

Create a small, end-to-end training experiment on the laptop. Start with a reference implementation and synchronous overlapping-subnetwork training, then add the other baselines required by Phase 2.

- Verify model construction, overlap handling, training loss, and evaluation.
- Check saving and resuming training, including optimizer state.
- Make configurations, seeds, metrics, and artifacts reproducible.

**Deliverable:** A trustworthy local training and evaluation pipeline.

**Exit gate:** Baselines behave as expected, and a complete run can be reproduced and resumed. Tiny-model results are sanity checks, not reproductions of the paper’s headline results.

**Paid GPU use:** None.

## Phase 5 — Integrate and test the proposed mechanism locally

Connect the validated protocol to actual training. Start with the simplest working configuration, then introduce the network and failure conditions relevant to the hypothesis.

- Run several independent worker processes.
- Measure communication, synchronization overhead, training quality, and recovery.
- Calibrate network emulation and distinguish injected delays from laptop resource contention.
- Run small ablations to determine which parts of the mechanism are useful.

**Deliverable:** A local comparison report with repeatable results and failure analysis.

**Exit gate:** There is enough evidence to justify further evaluation, with no unexplained correctness failures or training collapse. Otherwise, revise or stop here.

**Paid GPU use:** None.

## Phase 6 — Prepare and freeze the paid experiment package

Complete everything that can be prepared before renting hardware.

- Package the environment, datasets, configurations, launch scripts, checkpointing, and result collection.
- Test the full launch-to-report workflow locally, including interrupted runs.
- Prepare analysis scripts and plots using local results.
- Freeze the primary experiment matrix and code revision.
- Define total/per-run runtime and attempt limits, early-abort criteria, process teardown and operator rental-shutdown procedures. Under the user's later instruction for this pilot, rental costs and provider actions are user-managed; no provider teardown API is added.

**Deliverable:** A runnable experiment package with bounded allocations and cost illustrations for the user's rental decisions.

**Exit gate:** Each pilot run has a specific purpose, expected output, fixed runtime/attempt allocation and technical gate. The current user-managed-cost instruction supersedes the earlier requirement to obtain a monetary cap before completing preparation. Operator provisioning remains separate.

**Paid GPU use:** None.

## Phase 7 — Run a capped GPU pilot

Rent the minimum hardware needed to check the real execution path. Run a short baseline and proposed-method comparison.

**Deliverable:** Measured GPU memory requirements, throughput, startup overhead, and a revised cost estimate.

**Exit gate:** GPU execution is correct, results are collected reliably, and the main experiment matrix fits the budget. If problems appear, shut down the rental and return to local work where possible.

**Paid GPU use:** Small, separately capped.

## Phase 8 — Run the minimum decisive experiments

Execute the frozen experiment matrix in priority order:

1. The central baseline-versus-proposed comparison.
2. Repeated runs needed to assess variability.
3. Essential ablations.
4. Multi-machine validation where required to support distributed-performance claims.

**Deliverable:** A complete, traceable set of experimental results.

**Exit gate:** The evidence supports or rejects the central hypothesis. Expand the matrix only to resolve a specific unanswered question.

**Paid GPU use:** Capped main budget, released in batches.

## Phase 9 — Analyze and write

Perform analysis locally, including uncertainty, negative results, trade-offs, and limitations. Produce the research report and reproducibility package.

**Deliverable:** A defensible research contribution—or a clear negative result—with code and experiment instructions.

**Exit gate:** Claims match the evidence, and single-host emulation is clearly distinguished from physical multi-machine measurements.

**Paid GPU use:** None by default; any follow-up run requires a concrete justification.

## Progress

- [x] Phase 1 — Establish the research gap (bounded assessment; novelty remains conditional)
- [x] Phase 2 — Define the protocol and experiment contract (reviewed design; untested)
- [x] Phase 3 — Validate the protocol without model training (reviewed synthetic simulator)
- [x] Phase 4 — Establish tiny-model training baselines (reviewed CPU runs and frozen target)
- [x] Phase 5 — Integrate and test the proposed mechanism locally
- [x] Phase 6 — Prepare and freeze the paid experiment package (reviewed preparation; single-GPU gate subsequently passed)
- [ ] Phase 7 — Run a capped GPU pilot (Stage A passed; four-GPU B/C pending)
- [ ] Phase 8 — Run the minimum decisive experiments
- [ ] Phase 9 — Analyze and write

Current status: Phases 1 and 2 are complete as research/design stages, Phase 3 is complete as synthetic protocol validation, and Phase 4 is complete as reviewed local baseline training. The central question remains whether OSP plus DiLoCo-style infrequent synchronization reduces total communication while preserving full-model quality. See the [Phase 2 overview](research/phase2/README.md), [protocol](research/phase2/PROTOCOL.md), [experiment contract](research/phase2/EXPERIMENTS.md), [source/reconstruction decisions](research/phase2/SOURCES.md), and [review](research/phase2/REVIEW.md). These follow the [user decisions](research/PHASE2_DECISIONS.md). The OSP baseline is a documented reconstruction, and novelty remains unproven; neither prevents the scoped feasibility study. The [Phase 3 implementation](research/phase3/README.md) passes 26 tests and reproduces a frozen two-round trace; see the [independent review](research/phase3/REVIEW.md). This establishes bounded simulator behavior, not training quality or physical network performance. Phase 4 adds native R/O/D training, real checkpoint continuation, six residual attempts and eleven bounded LM attempts; see its [overview](research/phase4/README.md), [results](research/phase4/RESULTS.md), and [review](research/phase4/REVIEW.md). The frozen Phase 5 quality target is 2.051837249174714 nats per target byte. Phase 5 is complete as a reviewed bounded local combination study. C32 reached Q in one of three seeds and failed held-out quality comparisons; C8 reached Q in all three but did not pass the required quality/communication screen against full DiLoCo. Both concurrent LM probes were resource-censored. All 18 selected endpoint tests completed once. See its [overview](research/phase5/README.md), [results](research/phase5/RESULTS.md), [independent review](research/phase5/REVIEW.md), and [freeze](research/phase5/freeze.json). The shared ledger records 34/40 LM attempts plus six residual attempts. No GPU rental or paid provisioning occurred. Phase 6 has not started; an unsuccessful local screen does not authorize larger experiments.

The user subsequently requested an exploratory FLOP-matched Phase 5 follow-up. The [audited proposal](research/phase5/FLOP_MATCHED_PROPOSAL.md), [review](research/phase5/FLOP_MATCHED_REVIEW.md), and [follow-up records](research/phase5_flops/README.md) preserve the original study while comparing longer combined-method training with retained DiLoCo endpoints at approximately equal estimated training compute. The follow-up is complete: all six new runs reached Q, and both combined arms had lower test loss than both paired DiLoCo baselines at approximately equal estimated compute. C32 used about 15% fewer endpoint training/monitoring application bytes than D32, with about 47% more training data. This is an exploratory endpoint finding; the original all-seed best-D bytes-to-Q comparison remains incomplete. All 40 LM attempts are used. See the [follow-up results](research/phase5_flops/RESULTS.md). Phase 6 remains unstarted.

The user then authorized a separately bounded local study focused on communication to the same quality, preserving the closed historical ledger. Its [proposal](research/phase5_target/PROPOSAL.md) fixed nine fresh D8/D32/C32 runs at seeds 4–6, a common compute-based LR schedule with a held floor, a 2B cap, and stopping at the first two consecutive original-Q observations. All nine allocations and nine once-only checkpoint tests are finished. All six D runs and C32 seeds 4/6 attained Q; C32 seed 5 was OS-memory-pressure-censored and was not retried. The [results](research/phase5_target/RESULTS.md) show C32 using 50.3% and 58.9% of the cheaper baseline's traffic to Q in the two complete pairs, with lower observed stopping-model holdout loss. The primary three-seed communication screen and quality safeguard remain incomplete; the censored early checkpoint is diagnostic only. See the [overview](research/phase5_target/README.md) and [review](research/phase5_target/REVIEW.md). This prospective fresh-seed replication uses an already-seen corpus/holdout and does not establish a universal advantage or authorize paid work. The separate nine-attempt/six-hour ledger includes preparation and review; no historical budget was reset. Phase 6 remains unstarted.

The user's subsequent instruction to restart the failed work authorized exactly one separate C32 seed-5 retry. The [recovery amendment](research/phase5_target_retry/README.md) is complete: unchanged settings reproduced the original initial/160/352 state hashes and losses, attained Q at step 1,888, and passed its once-only selected-checkpoint test. Pairing that clean retry with the eight retained successful endpoints passes the unchanged three-seed communication and quality rules: median C32/best-D application bytes-to-Q ratios are 0.503395 common and 0.525827 with favorable baseline accounting. The [results](research/phase5_target_retry/RESULTS.md) preserve the original study's incomplete outcome and report the failed attempt separately. Missing interruption counters make failure-inclusive traffic a lower bound, so no exact failure-inclusive savings pass is claimed. This recovery comparison uses already-seen seeds/corpus/holdout, has its own one-attempt/two-hour ledger, and does not authorize further runs, paid resources or Phase 6.

The user subsequently authorized **Phase 6 GPU pilot preparation**, superseding the preceding historical no-Phase-6 status. The [new package](research/phase6/README.md) is additive and preserves historical source/evidence. It prepares one-GPU tiny correctness, four-GPU tiny synchronization/restart checks, and then a single-seed 19.1M-parameter D8/D32/C32 fixed-compute pilot. The user personally handles rentals and costs. The package has seven allocations totaling 100 supervised job minutes, strict source/config/data and technical gates, no fresh retries, and explicit operator rental-shutdown instructions. No GPU job, paid provisioning or Phase 7 result is claimed during preparation. The overlap sweep is deferred; the larger pilot has no calibrated Q or equal-quality savings pass claim. Phase 6's final preparation gate is recorded in its technical review and approval artifact.

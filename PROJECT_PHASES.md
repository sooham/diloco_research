# Research project phases

## Project context

Investigate decentralized training with overlapping subnetworks, primarily from a distributed systems perspective rather than optimizer design. The central question is whether memory-constrained workers can train overlapping portions of a model over unreliable, low-bandwidth networks without full-model replication or frequent global synchronization.

Source conversation: https://chatgpt.com/share/6ae931a1-fd9c-83e9-977f-59344a6d3ace

The specific contribution and novelty remain to be established through literature review. The earlier conversation is context, not independently verified evidence.

## Working principles

- Work through the phases sequentially, completing and reviewing each phase before opening the next.
- Treat each phase as an evidence gate: continue, narrow the scope, revise, or stop based on its results.
- Rent GPUs only after the research question, protocol, implementation, and experiment pipeline pass local validation.
- Never keep rented GPUs running while designing, debugging unrelated code, or analyzing results.
- Local testing cannot eliminate GPU-specific bugs or establish large-model performance. Reserve a small, separately capped GPU pilot before the main experiments.
- No spending cap has been set and no paid provisioning is authorized by this plan.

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

Build a minimal deterministic test harness using small arrays or synthetic updates. Exercise normal operation and relevant edge cases such as delayed messages, duplicate updates, worker departures, and recovery.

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
- Define total and per-run spending limits, runtime limits, early-abort criteria, and automatic resource teardown.

**Deliverable:** A runnable experiment package and itemized budget proposal.

**Exit gate:** Each paid run has a specific purpose, expected output, and bounded cost. The spending cap is agreed before provisioning.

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
- [ ] Phase 2 — Define the protocol and experiment contract
- [ ] Phase 3 — Validate the protocol without model training
- [ ] Phase 4 — Establish tiny-model training baselines
- [ ] Phase 5 — Integrate and test the proposed mechanism locally
- [ ] Phase 6 — Prepare and freeze the paid experiment package
- [ ] Phase 7 — Run a capped GPU pilot
- [ ] Phase 8 — Run the minimum decisive experiments
- [ ] Phase 9 — Analyze and write

Current status: Phase 1 research and review complete. See [research direction](research/phase1/README.md), [anchor evidence](research/phase1/OSP_EVIDENCE.md), [source coverage](research/phase1/SOURCES.md), and [review decision](research/phase1/REVIEW.md). Following the user’s clarification, the starting question is whether OSP combined with decentralized DiLoCo can preserve model quality while reducing total communication. Start with fixed masks and membership; specialized synchronization scheduling is a possible later direction, not the selected starting contribution. Algorithmic novelty and practical benefit remain unproven; Phase 2 must resolve the documented mechanism-specific prior-art and anchor-semantics gates. Phase 2 is in progress: [user decisions](research/PHASE2_DECISIONS.md) are recorded; the technical specification and experiment plan remain to be written. No implementation, experiments, or paid provisioning have occurred.

# Phase 2: smaller updates, less often

Reviewed design complete, 2026-11-02. See [review and revisions](REVIEW.md). This directory specifies future work; it reports no implementation or measured results. It follows the [user decisions](../PHASE2_DECISIONS.md).

> In DiLoCo-style infrequent synchronization, can overlapping subnetworks reduce total communication needed while preserving model quality?

**OSP means smaller updates. DiLoCo means less frequent updates. Can we combine them without losing model quality?**

The first experiment should answer that question directly. Four workers keep fixed, overlapping subsets of residual blocks. Each trains its own smaller model for several steps. At a scheduled boundary, the workers sharing a block combine their changes and agree on that block's next value. A lightweight coordinator tracks progress; workers perform the numerical aggregation. No training worker needs the full model.

We will use forward masking: an absent residual block is skipped altogether. This makes the memory premise testable. Backward-only masking still needs the full forward model and is outside the initial comparison. All workers retain the embedding, first and last blocks, final normalization and output head. Those shared components may limit savings; they stay in the accounting.

The synchronized full model exists at committed round boundaries. Evaluation assembles that model from the workers and runs every block. It does not average worker predictions or report the best subnetwork as the full model. Assembly costs count toward communication, time and memory.

The comparison starts with standard synchronous OSP, full-model DiLoCo, and their combination. Small controls distinguish the effects of local updates, reduced residency and outer momentum. Both DiLoCo variants receive the same small search over synchronization intervals; we compare against the best tested full-model alternative as well as the same-interval control.

The proposed communication screen requires reaching a predefined full-model quality target with at least 20% less counted communication than the best tested full-model DiLoCo alternative, while preserving quality within 0.02 nats per byte. A joint memory result additionally requires 10% lower measured peak training-tensor memory, including protocol buffers. Process and total host memory are reported separately. These are reviewer-accepted defaults for the first local screen, not user-confirmed numbers or claims from either paper; changes must be recorded before examining the affected results. All consumed data, estimated computation, elapsed time and failed/tuning work are reported. A method that sends less per round but takes too many rounds can fail in the tested setting.

The tiny residual task checks the implementation. A small byte-level language Transformer on WikiText-2 checks whether the idea is worth a larger study. Neither can establish publication-scale language-model quality, WAN speedup or novelty. No GPU size, runtime or rental price is assumed; those require later measurements and an agreed spending cap.

Read the documents in this order:

1. [Protocol](PROTOCOL.md): masks, optimizer equations, synchronization and evaluation.
2. [Experiment contract](EXPERIMENTS.md): bounded stages, baselines, quality decisions and accounting.
3. [Evidence and reconstruction decisions](SOURCES.md): exact anchors, inspected implementation, limits and closest prior mechanisms.
4. [Phase 3 handoff](HANDOFF.md): deterministic protocol tests before any model training.

The mechanism is an explicit reconstruction and composition of known ideas. The supplied OSP papers leave implementation details unresolved; those ambiguities are recorded rather than silently inherited. Overlapping partial models with local steps already appear in prior work. Demonstrating this particular fixed-mask language-model setup is feasible is separate from demonstrating a new research contribution.

Deferred: changing masks, worker churn, asynchronous updates, adaptive scheduling, compression, heterogeneous worker budgets, novel optimizer state transfer, large-model deployment and paid runs. Failure of the simple design first calls for diagnosis or a negative result, not an automatic move into these projects.

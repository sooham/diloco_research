# Phase 1 review

Date: 2026-11-02.

**Scope update after user clarification:** This review records the earlier scheduler-focused proposal. The current [README](README.md) instead centers on establishing OSP + decentralized DiLoCo feasibility and communication savings first. Scheduler-specific hypotheses, baselines and the provisional 10% target below are historical, not current commitments. The source limitations and correctness concerns still apply.

Research performed by the user-requested GPT-6 Astra sub-agent at extra-high reasoning effort. The parent agent reviewed the draft, requested revisions, and inspected the revised artifacts.

## Decision

Accept Phase 1 as a bounded literature assessment and selection of one falsifiable research direction. This is not acceptance of a novel algorithm or evidence that the hypothesis is true. Phase 2 has not started.

The candidate is to coordinate synchronization across overlapping component-holder graphs that compete for limited network resources. Keep masks and membership fixed. Defer churn, ownership migration, new optimizers and distributed checkpoint research.

The original broad combination of subnetworks, local updates and decentralized communication is not a defensible novelty claim. The revised report instead asks whether overlap-specific coordination can beat strong existing scheduling approaches at matched constraints and full-model quality. If ordinary scheduling suffices, reject algorithmic novelty.

## Review performed

- Independently inspected the supplied OSP main manuscript and supplement for synchronization, optimizer-state, mask-construction and evaluation assumptions. Confirmed the stated mask-repair pseudocode issue and the collective-description ambiguity.
- Independently checked primary material for ResIST, Partial Parameter Updates and GASLoC, and surfaced DisPFL, recent partial gossip and generic scheduling as novelty threats for the research agent to investigate.
- Reviewed all three Markdown artifacts for source attribution, separation of facts from inference, scope, local feasibility, falsification and budget discipline. This was a targeted audit, not an independent reproduction or second exhaustive literature review.

## Revisions required and incorporated

1. Use the two exact user-supplied OSP PDFs rather than silently substituting public SDP versions; record provenance and distinguish the versions.
2. Include fair/oldest-first, age/cost-aware and topology-aware holder-graph scheduling controls. Applying known techniques to each holder graph alone does not establish novelty.
3. Include reconciliation, snapshot assembly and evaluation in end-to-end time to confirmed full-model quality. Training-only timing is supplemental.
4. Treat common embedding/head/boundary components as possible bottlenecks and explicit falsifiers, rather than removing them to manufacture a gain.
5. Correct source-access wording and make incomplete full-text coverage explicit. No claim of exhaustive novelty verification is made.

## Carried-forward gates

- Before an anchor reproduction, resolve actual collective groups, mask repair, optimizer ordering and profiling accounting from code or clarification. Do not assume the manuscript's ambiguous descriptions are interchangeable implementations.
- Before claiming protocol novelty or passing the implementation gate, compare the concrete proposed mechanism with generic scheduling and the partially inspected IoT gossip paper. Its unavailable full text is a real evidence limitation, not evidence of absence.
- Specify update semantics, moment handling, evaluation assembly, admissible communication and memory limits in Phase 2. Synchronized-gradient Adam and local Adam followed by weight averaging are different algorithms.
- Freeze a small comparison matrix, quality target, statistical rule and useful-effect threshold before experiments. The report's 10% improvement target is provisional, not a user-approved final threshold.
- No GPU rental follows from this review. Paid resources remain gated by Phases 6–8 and an agreed spending cap.

## Artifacts and verification

The research direction, evidence audit and source register are saved alongside this review. The supplied PDFs were not modified or added to Git. Documentation links, source fingerprints and Git whitespace checks were checked before committing. No code, model training or infrastructure was created.

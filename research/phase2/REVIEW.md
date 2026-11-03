# Phase 2 review

Date: 2026-11-02. Research/design by the user-requested GPT-6 Astra sub-agent at extra-high reasoning effort; review and revision requests by the parent agent.

## Decision

Phase 2 is complete as a reviewed technical design and local experiment contract. The design answers the user-confirmed OSP + DiLoCo feasibility question directly. It does not establish feasibility, novelty, convergence or measured savings. Phase 3 has not begun.

The initial design uses four fixed workers, fixed forward-masked block subnetworks, local AdamW steps and holder-only averaging of reference-minus-local updates. A replicated outer Nesterov update produces common block values at committed boundaries. The coordinator handles metadata rather than storing or aggregating a full model. A separate evaluator assembles the full model.

## Review and revisions

The parent inspected the drafts and revised documents, independently checked DiLoCo/OpenDiLoCo primary descriptions and the pinned OpenDiLoCo outer-step implementation, and reviewed the accounting and comparison rules. This was a design audit, not execution or source-code reproduction.

Required revisions incorporated:

1. **Optimizer correctness:** preserve local Adam moments, define delta sign and Nesterov first-step behavior, and distinguish H=1 local-Adam/outer updates from synchronous-gradient OSP. Coverage-one and restricted SGD identities are specified separately.
2. **Shared-gradient clipping:** synchronous OSP uses one norm of the uniquely counted averaged gradient. Worker-specific clipping after reduction would break identical updates among holders. Local inner-step clipping in DiLoCo remains separate.
3. **Storage accounting:** free or reuse gradient storage before creating deltas; count committed references, momentum, staging, activation and serialization/optimizer scratch. The 28-bytes-per-owned-parameter buffer ledger is not a total peak-memory bound.
4. **Evaluation integrity:** pause at committed boundaries, assemble a single complete model, charge snapshot/evaluation costs, and require communication savings to survive a favorable full-model baseline that evaluates without exporting a snapshot.
5. **Fair comparisons:** C32 is the primary combined arm; C8 remains secondary. Both full-model DiLoCo intervals receive a defined tuning opportunity and remain comparators. A post-hoc winner cannot silently replace a failed primary result.
6. **Explicit quality rule:** freeze the target from baseline calibration before inspecting combined-model quality. Specify paired uncertainty and per-seed guards, final checkpoint selection, incomplete runs and failed-target reporting. Three seeds are a feasibility screen, not a powered equivalence study.
7. **Complete communication accounting:** define sender-counted payloads and serialized frames; include control/scalar/snapshot traffic. Modeled application bytes remain distinct from measured wire traffic. Shared parameters and unequal holder counts prevent simply multiplying by block coverage.
8. **Cost and scope limits:** cap local attempts and elapsed work across stages, including failed runs and evaluation. Separate communication feasibility from a joint memory claim. Keep networking claims, larger-model validation, novel scheduling and paid resources out of this phase.

## Design choices and remaining limits

The numerical thresholds (0.02 nats/byte quality margin, 20% communication reduction, and an additional 10% training-tensor-memory reduction for a joint claim) and local run caps are reviewer-accepted defaults for the first screen. They were not supplied by the user or inferred from paper guarantees. Amend them only through a dated design change before examining results for the changed comparison. None is a financial spending authorization.

The OSP baseline is explicitly a reconstruction because its exact implementation is unavailable and some manuscript descriptions conflict. Cyclic masks and holder collectives are specified choices, not claims to reproduce the reported paper runs.

Closest prior work already covers substantial parts of the combination. Remaining publication/novelty questions, including incomplete source access, do not prevent a transparent feasibility implementation of known ideas. They do prevent an unsupported claim of a new protocol. The old scheduler-specific gate is superseded by the current scope.

Dataset revision, runtime versions, concrete control-frame fixtures and measured resource estimates are deliberately frozen at their specified later preparation gates. No dataset was downloaded and no runtime compatibility, memory use or training speed was measured in Phase 2.

## Handoff and verification

[HANDOFF.md](HANDOFF.md) defines the next small-array tasks and independent correctness checks. Phase 3 is the next phase; this review does not start it.

Before committing, the parent checked local document links, required files, central-question consistency and Git whitespace. No model code, package installation, training run, benchmark, network service or paid resource was created.

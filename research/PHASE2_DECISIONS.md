# Phase 2: user decisions

Confirmed by the user on 2026-11-02. These decisions guide the technical specification; they are not a completed protocol or authorization for paid experiments.

| Question | Agreed direction |
|---|---|
| Research outcome | Establish feasibility step by step, with a paper as the eventual aspiration. |
| Membership and assignments | Start with fixed workers and fixed overlapping subnetworks. |
| Synchronization | Begin with coordinated synchronization after several local training steps. Fully asynchronous execution is deferred. |
| Coordination | A lightweight coordinator may arrange communication. Model-update aggregation should remain among workers; a central full-model aggregator is not the intended design. Testing direct worker-to-worker communication is an eventual milestone, not a requirement to build the complete network transport immediately. |
| Models | Tiny residual models for correctness checks, then small language-model Transformers for the main research question. |
| Quality | Aim to match full-model DiLoCo within a predefined tolerance, accounting for experimental variation. Also report the quality-versus-communication trade-off. Choose the numerical tolerance once the task and metric are selected. |
| Existing implementations | The user has no OSP or DiLoCo implementation available. Inspect suitable public implementations and their licenses; do not assume they match the supplied OSP PDFs. Document any reconstruction and unresolved semantics. |
| Available hardware | Apple M1 Pro with 16 GB memory. Keep local experiments small and measure actual resource use before increasing worker/model counts. No other hardware access has been specified. |
| Budget | Keep costs low. No maximum budget has been set and no paid provisioning is authorized. Agree on a cap before renting resources. |
| Deadline | None. Favor staged validation over rushing to paid experiments. |

## Design work following these decisions

Define the precise subnetwork assignment, local training and synchronization rules, update aggregation, optimizer-state handling, full-model assembly and evaluation. Select a minimal set of baselines and a small experiment matrix, with explicit quality, communication, compute, memory and time accounting. Check the concrete design against the closest prior work.

Start from the user-confirmed question in [AGENTS.md](../AGENTS.md). Do not substitute a specialized scheduling or fault-tolerance project for the basic OSP + DiLoCo feasibility question.

Phase 2 design is complete and reviewed: see the [overview](phase2/README.md), [protocol](phase2/PROTOCOL.md), [experiment contract](phase2/EXPERIMENTS.md), and [review](phase2/REVIEW.md). Numeric screening thresholds and local work caps in that contract are design defaults, not additional user answers. This was the status at Phase 2 completion. For implementation progress and subsequent evidence, use [the current roadmap](../PROJECT_PHASES.md).

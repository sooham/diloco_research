# Stage D · Confirmation

[Selection and order](protocol/selections.json) are fixed before the fresh seeds. B9 and C9 each use 50% coverage and H200. Removing the [C6 supervision exception](../stress_c_400m/runs/C6/) leaves C9 selected. Use the published [A–E plan](../../RESEARCH_PLAN.md) and its linked frozen A–D revision. The C4 cache, A–D sources, calibration thresholds and training configuration are unchanged.

The execution order is A, B, C, D with its once-only holdouts, then E. The [Stage E protocol](../../extended/protocol.json) was specified before D. Running the separately timed E extension first would exceed the original A–D deadline. E cannot change D selections and consumes no holdout examples.

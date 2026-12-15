# Phase C · 400M English C4

The [revised plan](../../RESEARCH_PLAN.md) compares training budgets only.
The three DiLoCo references determine a new target for this model size.
Combined runs use the same 1,000-update warmup and constant 0.0004 peak.
Rank 0 receives the missing blocks for evaluation. The validation workload
stays separate from the training counters.

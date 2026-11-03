# Future experiment backlog

Updated: 2026-11-03. This is a living list of proposed experiments, not authorization to run them. **No experiments are launched by this document.** Follow the phases and gates in [PROJECT_PHASES.md](PROJECT_PHASES.md). The user subsequently authorized [Phase 6 pilot preparation](research/phase6/README.md) and personally manages rental costs. The overlap sweep below is explicitly deferred until after the staged GPU pilot; it remains unrun and has no run allocation.

Our question: **Can overlapping subnetworks reduce total communication to the same model quality when combined with DiLoCo-style infrequent synchronization?**

The recovery-amended local comparison is encouraging: C32 passed the chosen quality safeguards with roughly half the cheaper DiLoCo baseline's communication at the median. That is limited evidence on a small model and already-seen seeds/data/holdout. It is not proof that every overlap, model or setting works. See [the reviewed results](research/phase5_target_retry/RESULTS.md).

## Legend

| Label | Meaning |
|---|---|
| R | Full-model training, sharing gradients every step |
| O | OSP alone, sharing gradients between holders every step |
| D8 / D32 | Full-model DiLoCo, synchronizing every 8 / 32 local steps |
| C8 / C32 | OSP + DiLoCo, synchronizing every 8 / 32 local steps |
| Coverage | Fraction of the four interior blocks held by each worker in the current model; the precise meaning of our overlap setting |
| Q | A predefined full-model quality target |
| FLOPs | Estimated computation; report the counting convention |

## Prioritized checklist

Every entry starts as **proposed / not authorized**. Check it off only after its results and review are linked below. The list is a menu ordered by usefulness, not a requirement to run every combination.

| Done | ID | Experiment | Question and proposed comparison | Priority / stage |
|---|---|---|---|---|
| [ ] | E01 | **Vary overlap with C8 and C32 fixed** | Keep synchronization intervals at 8 and 32. Vary interior-block coverage through 25%, 50%, 75% and 100%; compare with D8/D32 and matching O controls. Find how little overlap preserves quality and whether more overlap pays for its larger messages. Details below. | First candidate; small local design |
| [ ] | E02 | Independent replication | Repeat the central D8/D32/C32 comparison with fresh paired seeds and a new, genuinely unexamined evaluation split or corpus. Freeze settings before examining it. Determine whether the amended local finding repeats. | High; local if feasible, otherwise gated pilot |
| [ ] | E03 | Separate compute and data effects | Compare R/O/D/C under equal training FLOPs, equal training data, and communication to the same Q as distinct views. Match schedules and tuning opportunities within each view. Determine whether gains depend on extra data, compute or scheduling. | High; bounded local comparison |
| [ ] | E04 | Vary synchronization frequency | At a fixed coverage selected before this experiment, sweep a small range such as H=1, 8, 16, 32, 64 for D and C. Find where less frequent communication begins to hurt convergence. C1 is not the same algorithm as O. | After E01; small local sweep |
| [ ] | E05 | Multiple quality targets and longer training | Use several predeclared targets, including a stricter target than today's Q, and a bounded longer horizon. Compare full quality-versus-cumulative-byte curves. Check whether savings persist when better quality is required or convergence slows. | High; local screen before scale-up |
| [ ] | E06 | Actual memory and concurrent-worker behavior | Compare D and C at equal batch/model settings, including parameters, gradients, optimizer state, activations, communication buffers and evaluator. Measure live tensor/storage peaks and concurrent execution separately from sampled process RSS. Check whether smaller workers deliver real memory savings. | High unresolved question; validate tools locally, GPU measurement later |
| [ ] | E07 | Different fixed subnetwork assignments | Hold worker count and coverage fixed, but use several balanced block assignments. Check whether the result depends on one lucky mask or block placement. Keep masks fixed throughout each run. | After E01; focused robustness check |
| [ ] | E08 | Larger models and another dataset | First use a minimal capped GPU pilot, then compare full DiLoCo and the selected combined configuration at increasing model sizes and on another corpus. Include O/R where needed. Test whether the small-model advantage survives scale and task changes. | Phases 6–8 only; budget required |
| [ ] | E09 | Real network cost and wall-clock benefit | First calibrate local delay/bandwidth emulation, then run on separate machines with direct worker-to-worker communication. Measure actual wire bytes, startup/teardown, synchronization time and time to Q across bandwidth/latency settings. Check whether fewer application bytes translate into practical savings. | Local preparation, then gated multi-machine work |
| [ ] | E10 | Different numbers of workers | Compare feasible counts such as 2, 4 and 8 while keeping model, target and fairness rules explicit. Rebuild balanced masks so the full model stays covered; report holder counts, global batch and aggregate compute. Check how communication and convergence scale. | After fixed-four-worker evidence; hardware-gated |
| [ ] | E11 | Unequal data across workers | Compare the current randomized distribution with predeclared, increasingly different data partitions across fixed workers. Check whether local data differences undermine the combined method's quality or savings. | Later robustness test |
| [ ] | E12 | Focused algorithm ablations | Revisit selected controls such as outer Nesterov versus endpoint averaging, retained versus reset local optimizer state, and C1 versus O. Change one mechanism at a time to explain which parts matter. Prior C1/A32 checks are preliminary, not a complete ablation study. | Only where a specific unanswered mechanism question justifies it |
| [ ] | E13 | Complete interruption/recovery accounting | If making an end-to-end cost claim that includes failures, validate durable counters and predeclare a small interruption/restart test. Charge all failed work, repeated evaluations, setup and recovery. Resolve the current missing-counter limitation rather than assuming failed work costs zero. | Conditional on such a claim; keep scope narrow |

## E01: overlap sweep requested by the user

**Hold C8 and C32 fixed and vary only the overlap setting.** Keep four workers, the same full six-block model, data order, seeds, optimizer, precision and batch settings. Run C8 and C32 as two separate series. Shared first/last blocks and input/output components remain unchanged.

For the current block-level construction, use these candidate settings:

| Interior coverage | Interior blocks per worker | Total blocks per worker | Holders of each interior block in a balanced assignment |
|---|---:|---:|---:|
| 25% | 1 of 4 | 3 of 6 | 1 |
| 50% — current setting | 2 of 4 | 4 of 6 | 2 |
| 75% | 3 of 4 | 5 of 6 | 3 |
| 100% — full-model control | 4 of 4 | 6 of 6 | 4 |

These percentages are **not percentages of total parameters or pairwise shared weights**. At 25%, interior blocks have no cross-worker overlap, but the first/last blocks and input/output components are still shared. Full-model coverage must be preserved. Report actual parameter counts and holder counts for every setting. At 100%, verify that C's numerical behavior agrees with the corresponding full-model D control under identical settings; do not assume equivalence merely from the label.

The candidate core is eight C configurations: two intervals times four coverages. This is not an eight-run allocation: paired seeds, baselines and controls add runs. Price the complete matrix before approval. The previous 50% results and optional 75% diagnosis provide context but do not replace a balanced sweep under one contract.

For each setting:

- Measure **total communication to Q**, full-model held-out quality, training/monitor/test FLOPs, data consumed, elapsed time and memory.
- Compare C8 with D8 and C32 with D32, **and compare each C against the cheaper attaining D baseline**. Do not pick only the favorable comparator.
- Include matching O settings to distinguish overlap effects from infrequent synchronization. Use R as a full-model reference where needed.
- Show equal-compute and equal-data results separately. A smaller subnetwork can train more steps under the same compute cap; label that extra data clearly.
- Select candidate settings on development data, then validate a frozen choice independently. Do not use the final holdout to select the best coverage.

## Rules before promoting an item to a runnable experiment

1. Write the precise question, minimal configuration matrix, controls, paired seeds and fixed-versus-varied settings. Candidate values above may be revised **before** results are observed.
2. Declare quality targets/tolerances, learning-rate schedules, compute/data fairness rules, stopping conditions, failure/retry policy and analysis. Size repetitions for the claim and available budget; do not assume three seeds always suffice.
3. Validate code, accounting and analysis locally. Preserve historical reports, frozen source and ledgers. Treat reused test data and outcome-driven follow-ups as exploratory.
4. Set attempt, time, memory and spending limits. Prepare automatic teardown before any rental. A backlog entry does not open a new phase or authorize spending.
5. Retain negative, failed and censored outcomes. Report application bytes versus actual wire bytes distinctly, and separate training, monitoring, testing and recovery costs. Never treat missing counters or an unreached Q as zero cost.
6. Add a dated run-plan link when approved, then result/review links when finished. Update the checklist without deleting historical outcomes.

## Deferred scope

Worker churn, fully asynchronous execution, dynamic masks and heterogeneous model scheduling are not default next experiments. Add them only if evidence makes them necessary to answer the central question. Novelty review is a separate research task; positive experiments alone do not establish novelty.

## Execution record

No backlog items have been launched. Existing Phase 5 studies remain linked from [the roadmap](PROJECT_PHASES.md); this backlog records future work only.

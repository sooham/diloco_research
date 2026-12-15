# From execution checks to a full-C4 research comparison

Research question: can fixed overlapping subnetworks combined with infrequent
DiLoCo synchronization reduce total communication to comparable model quality?
The combination is a hypothesis. A working run or a smaller update does not
establish it. This plan extends the [preliminary protocol](PRELIMINARY.md) without
changing any archived study, result, or resource ledger.

This earlier proposal covers the preliminary experiments. For the 150M and
400M stress study use the [revised research plan](RESEARCH_PLAN.md). It
defines the training-only budgets, single-rank reconstruction and rerun scope.

## 1. Establish execution correctness

Run the tiny numerical fixtures and the three supplied preliminary C4 configs.
Require finite losses, agreement among holders after synchronization, private
Adam state, correct accumulation, and complete checkpoints. Verify continuation
on small fixtures. Record failures and fixes. Stop on host resource failures.

The preliminary runs retain the paper's 1,000-step warmup. Four R updates or 50
D/C updates therefore cannot assess convergence. Their role is to validate the
implementation and measure throughput/memory before allocating longer runs.

## 2. Run a bounded paired comparison

Use R (DDP), D50 (DiLoCo), O (SDP), and C50 (DiLoCo + SDP). Keep the 59.9M
implementation, two workers, tokenizer, precision, seed, inner optimizer, and
sampling identical. O and C50 share one fixed block assignment. D50 and C50
share H=50 and the same outer optimizer. O versus R isolates the effect of
subnetworks with per-step gradient averaging. C50 versus D50 measures it under
infrequent synchronization. C50 versus O tests adding DiLoCo to the same
subnetworks. Account for different transport implementations when comparing
elapsed time, since R uses native DDP and O uses per-holder reductions. Expand the
prepared training selection before increasing the number of updates so the
same short prefix is not repeatedly reused without being reported.

An initial one-hour-per-arm allocation can target about 400 updates per arm,
subject to the measured runtime and an explicit wall-time cap. This exposes
multiple outer updates and roughly 419 million global target tokens per arm.
It is still below the end of warmup. Preserve the schedule rather than silently
accelerating it to manufacture a short-run result. Use a larger, fixed monitoring
prefix and report its exact token count. Freeze source, all configs, data hashes,
and the comparison rule before launching a paired set.

First compare equal data exposure and report the different compute required by
C. A subsequent comparison may give C more updates to match estimated compute;
report its extra data exposure and do not merge the two questions. Do not tune
the final holdout or select the most favorable stopping point retrospectively.

Gate: correct repeated outer updates and useful loss movement, no unexplained
collapse, measured costs within the allocation, and enough information to choose
a defensible larger-run budget. This stage is a screening result, not a claim of
full pretraining quality or statistical significance.

## 3. Freeze a quality-target study

Use dedicated calibration data/runs to choose a reachable monitor-loss target
Q. Freeze Q before the comparison C runs. Keep monitoring and final evaluation
documents disjoint. The historical byte-level WikiText Q must not be reused for
tokenized C4. Record the chosen quality tolerance, communication screen, maximum
updates, evaluation grid, LR horizon, and stopping rule prospectively.

Use paired initializations and data orders across at least three seeds. Stop an
arm at the first two consecutive qualifying monitor observations, subject to its
cap. Evaluate its selected full-union checkpoint once on the fixed final
evaluation split. A missed target is a miss; an interrupted/resource-censored run
is censored, not a convergence failure. Preserve failed-attempt costs separately.

Primary comparison: total communication to Q, with a final-quality safeguard,
against the cheaper eligible full-model reference. Report each seed and the
paired aggregate, including uncertainty. Also report tokens consumed, estimated
FLOPs, elapsed time, GPU/host memory, and checkpoint/evaluation overhead. State
explicitly when a small sample is inconclusive.

Current NCCL counters measure submitted tensor operand bytes, not actual PCIe or
network wire bytes. Keep them separate from measured socket traffic and host
staging. A bandwidth claim needs suitable transport measurement; a two-GPU,
single-host result does not establish a decentralized WAN speedup. The present
data schema has `train`, `monitor`, and optional `tune` and `holdout`. Preparation
keeps their configured source ranges separate. The explicit bounded
[final-evaluation workflow](FINAL_EVALUATION.md) selects the completed run's
checkpoint and retains a separate one-attempt ledger. It does not replace the
prospective protocol or establish the final-quality claim by itself.

## 4. Expand to the full English C4 dataset

Full C4 means selecting all 1,024 English training shards at a pinned revision,
not downloading the multilingual repository indiscriminately. The generic
reader can consume an explicit ordered file list and stream gzip shards. The
full-data recipe should omit the preliminary source-byte cap, use a separate
cache directory, and preserve the same tokenizer. Monitoring/final evaluation
must remain separate from training.

Before preparation, estimate packed storage and preparation time from a few
representative shards, including uncertainty and room for checkpoints. Verify
actual allocated disk/quota, not only the container's filesystem view. Record
the final cache size and token counts. Never download or tokenize C4 on the Mac.
Stop if resource limits prevent the work.

The sharded path now supports explicit preparation resume and bounded open
mappings. A once-per-launch full content verification passes its manifest to
workers, which check file identities while reading. Tiny fixture tests cover
interruption, corruption, cross-shard contexts, and supervised execution; full-C4
preparation/startup throughput has not been measured. See [FULL_C4.md](FULL_C4.md)
for generated recipes and commands. A generated plan does not launch a job.

Use block shuffling to bound permutation memory, and record that sampler change.
Test its epoch coverage and worker disjointness before the study. Ensure the
prepared corpus supplies the intended token budget without unreported repetition.
Full-dataset access and consuming every token exactly once are different things.

Start with the same 59.9M implementation across R/D/O/C. Only after that comparison
passes its gates consider the paper's 150M dimensions (12 layers, width 896,
16 heads of size 64), with a newly frozen C mask and fresh memory/throughput
checks. Keep every arm in an individual comparison on the same full model.
Never compare a small C model to a larger R/D model as evidence for this question.

## 5. Decide what the evidence supports

The paper's 88,000-update horizon takes days per arm on this host based on the
preliminary throughput. Runtime authorization and the next-stage allocation
must therefore be explicit; the short checks are not an open-ended run command.
Do not automatically launch every proposed stage from a shell loop.

A successful result needs less total communication to the frozen quality target
and an acceptable full-model final quality, with the memory/compute/data/time
trade-offs visible. If C saves tensor volume but needs enough extra training to
erase that saving, the research screen fails. If neither reference reaches Q,
or resource censoring removes a required comparison, the result is incomplete.
Feasibility on this setup and novelty relative to the literature remain separate
questions.

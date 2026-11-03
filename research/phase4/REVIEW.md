# Phase 4 independent review

Status: accepted for the local baseline gate. Phase 5 has not started. Implementation was delegated to GPT-6 Astra at extra-high effort. The parent reviewed incremental checkpoints and requested corrections before accepting longer runs.

## Scope

Build and validate native CPU training for the full synchronous reference (R), synchronous forward OSP (O), and full-model DiLoCo (D8/D32). Establish the baseline quality target before combined-method quality is viewed. OSP plus DiLoCo training remains Phase 5.

## Review and corrections

- Verified true owned-only block construction, stable named initialization, causal attention and a single tied embedding/head Parameter and optimizer state.
- Reviewed holder-normalized gradient averaging and one norm across unique averaged tensors. OSP holders must receive the same clipping factor and retain identical AdamW states.
- Checked native local AdamW, reference-minus-endpoint sign, outer Nesterov equations, preserved Parameter identity and persistent local moments/counters against independent reference calculations.
- Required checkpoint shape/dtype checks before copy operations, exact native optimizer groups/parameter associations, complete worker states and file hashes. Automatic broadcasting/casting must not conceal incompatible saved state.
- Required actual data-stream continuation and a separate-process CLI stop/resume check, beyond tests that merely supply the same batches externally.
- Corrected epoch handling so unequal worker-shard tails cannot advance workers to different shuffle epochs. Dropped tail segments are explicit. UTF-8/newline processing and validation midpoint separation have fixture tests.
- Required explicit active-session accounting so time between project sessions does not exhaust the active-hour budget. Failed/interrupted work retains consumed time and steps; no attempt reset on resume.
- Required discarded post-checkpoint evaluations to remain charged as work but be excluded from learning-rate/target selection after replay.
- Narrowed the ignore rule so the dependency lock is tracked. Included imported Phase 3 code in provenance, and verified exact saved source snapshots against recorded hashes, including the recovered preliminary run.
- Required common data/runtime/source across tuning trials and target runs. The target uses the prescribed distinct evaluations, not an arbitrary best checkpoint.

## Independent verification

The parent independently ran all 21 final training tests and all 26 unchanged Phase 3 tests successfully; the frozen Phase 3 scenario still matches exactly. A deliberately interrupted residual R run resumed at step 64 and reached the same final state hash as the uninterrupted 128-step run. R/O/D8/D32 each reduced loss on the residual validation task; the fixed-batch R check reached 100% accuracy and loss approximately 0.017.

The parent inspected the three 32-step language-model resource reports: all completed with normal memory pressure, and process peak RSS stayed below 463 MiB. The implementation reports 1,239,040 unique LM parameters and 842,496 owned parameters per OSP worker. These observations justify the bounded local baseline runs; they do not establish concurrent performance or a memory saving.

Both 2,048-step DiLoCo calibration runs completed. The parent independently loaded both final native checkpoints before the later runner-only fix, verified their state hashes, data cursors and tied weights, and recomputed the target from raw scheduled metrics:

| Baseline | Monitor loss at 1,920 | Monitor loss at 2,048 | Mean |
|---|---:|---:|---:|
| D8 | 2.041977846994996 | 2.021696651354432 | 2.031837249174714 |
| D32 | 2.069669872522354 | 2.0512163676321507 | 2.0604431200772524 |

The frozen target is **Q = 2.051837249174714 nats per target byte**. All six tuning trials and both target runs share the same recorded source/runtime/data. The selected LR is 0.001 for R/O/D, with D32 inheriting D8's selection. Official test data and combined-method quality were not accessed.

There were six residual attempts and eleven LM attempts, all ultimately complete. The actual attempt durations total about 18 seconds for residual checks and 17.25 minutes for LM work; preparation/review are additionally and conservatively charged in the persistent active-session ledger. The maximum observed process peak across these runs was about 469 MiB. These figures are local observations, not future runtime guarantees.

The parent independently verified the evidence index (21 tracked artifacts and all 17 local attempt/checkpoint/log/source sets) and checked every source hash for the eight tuning/target runs against the preserved Git calibration revision. The final closed session charges 3,936.395 seconds (about 65.6 minutes) to the shared 24-active-hour LM budget; 29 of 40 LM attempts remain. No clock continues running between phases.

## Post-calibration recovery correction

Review identified an abrupt-interruption window where a complete checkpoint can be newer than its progress report. Subtracting the newer checkpoint's snapshot count from the older report would undercount evaluation work. The final runner now rejects mismatched report/checkpoint step, state hash or snapshot count before loading or training, and excludes incomplete checkpoint directories. Two regression tests exercise both validation and the actual runner failure path, including retention of prior cost. The affected attempt must be treated as failed; silently reconstructing lost accounting is unsupported. No measured calibration attempt encountered this window.

The exact calibration implementation is preserved in Git at `fe97f9d844109d251d6b0d28ec4b4d6710fe0670`. The subsequent recovery guard changes no model, optimizer, data, evaluation or selection equations. Strict source checks intentionally mean calibration checkpoints must be loaded with their recorded revision, not silently with the changed runner. The README explains this provenance boundary. All recorded source snapshots, logs and checkpoint hashes remain available locally; compact evidence is tracked in Git.

## Interpretation boundaries

Phase 4 uses four sequential logical workers in one CPU process. Aggregation is in-process, and modeled tensor payloads exclude headers, control messages and scalar-norm traffic. Application/wire bytes are deliberately unmeasured. Phase 5 must run baselines and the proposed method through the same measured communication path; it cannot compare these estimates with measured combined-method bytes.

Native boundary allocation inventories are not peak-live-tensor measurements. RSS includes the sequential workers, evaluator, runtime and observed scratch; sampled host occupancy includes unrelated applications. Structural FLOP estimates identify unsupported operators and approximate backward/optimizer terms. No distributed throughput, large-model performance, publication novelty or OSP-paper reproduction is claimed.

Only training and validation data are used; official test data remains unopened. No combined-method training or paid provisioning is authorized by completing this phase.

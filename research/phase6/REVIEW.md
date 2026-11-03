# Phase 6 independent review

Status: **approved for Phase 6 preparation completion, 2026-11-03**. The parent reviewer reviewed the GPT-6 Astra extra-high-effort agent's implementation, returned findings for correction, and independently repeated the local checks. This is not GPU validation or authorization for the agent to provision hardware.

## Scope

Prepare and locally validate the staged GPU pilot. Do not rent hardware or run paid experiments in this phase. The user manages rental provisioning and spending; technical time, step and attempt limits still apply. Earlier experiment records and runtime sources remain immutable.

The proposed transport is GPU computation with CPU-staged direct AF_UNIX peer messages on one host. Its application-byte counts do not measure physical network traffic, optimized NCCL performance, or communication between separate machines. The CPU full-model evaluator remains a separately reported resource.

## Findings and resolutions

- Native noncapturable Adam checkpoint loading must retain its scalar step counters on CPU while restoring moment tensors to the parameter device. The implementation was revised to load checkpoint tensors on CPU and use the native optimizer loader, with explicit device validation.
- Peer tensor staging counters exclude other GPU-to-CPU work, such as state hashing. Their label must make that scope clear.
- The separate evaluator must report its CPU memory use. Worker GPU peaks alone do not describe the complete job.
- The wider model has 19,111,936 full parameters and 12,807,168 parameters per combined-method worker. The combined arm's complete-round compute cap is 736 updates, not 768.
- Monitoring uses a fixed smaller sample for this short pilot. The historical Phase 5 quality target cannot be applied to it.
- A successful report alone cannot open the next stage. The supervisor ledger, frozen specification, dataset identity and durable artifact hashes must also agree. A killed supervisor or modified checkpoint cannot silently pass a gate.
- A resumed stage skips verified completed allocations without granting a retry. Internal child launches require an active matching supervisor reservation. Failed allocations remain visible in analysis and cannot claim complete traffic.
- The process-group guard cleans up worker/evaluator descendants on timeout or controller failure. Linux uses `/proc` rather than assuming a process-list utility exists in the slim container. RSS reporting is explicitly sampled, not a true joint physical-memory bound.
- The Docker build context and dependency-copy path were aligned. The pinned Linux image remains unbuilt locally; wheel metadata verification does not establish runtime compatibility.

## Independent verification

- Initial model/reference and checkpoint-continuation fixtures passed independently: two tests, 4.756 seconds.
- The historical evidence verifier passed with local artifacts and historical source checking, including the original Phase 5 and FLOP-matched evidence packages.
- All 26 synthetic simulator tests passed under Python 3.14.6. Running that historical suite under the training environment's Python 3.12 changes one frozen float trace; no historical trace or implementation was altered to accommodate that interpreter difference.
- All 57 historical training tests passed under `.venv` Python 3.12.12 in 62.788 seconds.
- Final Phase 6 suite: 12 tests discovered, 11 passed, one explicitly skipped because CUDA is unavailable; 14.069 seconds. Coverage includes full-coverage C matching D, owned state/reference/Adam retention, exact restart, source/config rejection, killed-worker failure, whole-process-group timeout, persistent limits, stale completion gates, artifact tampering and failed-report analysis.
- An independent fresh `dry-run --root .phase6-local/reviewer-final` passed through the real subprocess supervisor, worker transport, checkpoint, continuation and analyzer. Its three sessions took 4.392, 3.766 and 4.398 seconds. Uninterrupted and resumed final state hashes both equal `25dabd391b393a7e3cc36e85bb156725defef5e3a02b6a08d72e090db7ce63b0`. Measured application bytes were 2,134,926 versus 2,408,480: restart overhead was retained. Both had 713,312 training tensor payload bytes. These are two-update residual correctness fixtures, not LM research results or GPU measurements.
- All 61 frozen files, the local validation artifact, the generated matrix and the prepared dataset hashes verified. The dataset manifest hash remains `7e8adbf934a4f763c8a8b99261533788b4717edf636af8667952bc17748b4aaf`.
- The final staged `git diff --cached --check` and shell syntax checks passed. A trailing source blank line and generated CSV line endings were corrected before regenerating and independently rechecking the final freeze. Historical runtime files and closed study ledgers were not modified.

## Approved freeze and remaining hardware gates

Approved freeze SHA-256: `e0eba0bdd9a93605593d88a70ba550eb65c4a9485d86a3aa3d1130ec5aac2878`. `technical_approval.json` binds this exact package. The source inventory, rather than a self-referential Git commit identifier, freezes new source content; the commit containing this review provides repository provenance.

The shared larger-model compute ceiling gives D8 100%, D32 99.9519% and C32 96.1064% of the budget. This is a bounded common-budget comparison, not exact FLOP equality. The one-seed pilot has no calibrated quality target and cannot establish equal-quality communication savings.

Phase 6 preparation is complete. Actual CUDA agreement, driver/container compatibility, GPU allocator peaks, throughput and four-GPU execution remain mandatory Phase 7 checks. No GPU rental, paid experiment, fresh LM research run or official-test access occurred in this phase. The user operates rentals and billing; process termination does not terminate a rental. No unresolved local-review blocker remains.

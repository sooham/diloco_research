# Stage B · 150M English C4 · seed 101

Screening in progress. Each completed slot will include the round log, full-model observations, TensorBoard event file, counters, telemetry, checkpoint manifest and structured ledger. No holdout evaluations in Stage B.

The [study protocol](../../STRESS.md) and [matrix](protocol/matrix.json) were frozen before Stage A. Stage B runs sequentially on four RTX 5090s with the optional TensorBoard writer enabled through [the slot launcher](../../scripts/stage_b_arm.py). The study checkout stays at d819ad2 with the exact working tree recorded by the matrix source hashes. This publication branch retains those sources.

- B1–B3 calibrate the target from D50, D100 and D200 at step 1,600. Freeze the median plus 0.02 nats/token before B4.
- B4–B6 and B7–B9 use 75% and 50% coverage at the same three synchronization intervals.
- B10 and B11 are DDP and synchronous 50% SDP controls.

This report will compare validation loss, training FLOPs, communication and tokens. Wall time is recorded for resource accounting only. Data and checkpoint tensor files remain on the study host.

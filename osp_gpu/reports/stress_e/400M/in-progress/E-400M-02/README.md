# E-400M-02 · In-progress training log

Captured at 2026-12-15T17:25:26+00:00. This snapshot covers the 400M full DiLoCo H100 reference on English C4, seed 101. It is separate from completed runs and excluded from calibration and comparisons.

- The [round log](rounds.jsonl) contains 17 complete synchronized rounds through update 1,700 of 10,000.
- The [monitor table](monitor.csv) has 5 full-model observations including step zero. The last recorded evaluation at step 1,600 scored 4.109260 nats per target token.
- The [TensorBoard event file](tensorboard/) agrees with the logged rounds, learning rates, monitoring scores and budget counters at capture. The [telemetry](telemetry.jsonl) contains 574 complete samples with stable local GPU labels.
- The [live report](report.json), [configuration](run.json), [attempt](attempt.json), [session log](session-1.log) and [ledger](ledger.json) reflect the running process. No endpoint or checkpoint is implied. A successful final export supersedes this snapshot in the 400M runs directory.

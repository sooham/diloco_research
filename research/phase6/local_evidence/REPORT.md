# Pilot report

Pilot curves only: one seed, no calibrated Q, no quality/savings pass claim.

GPU compute with CPU-staged AF_UNIX peer application bytes; no wire/WAN/NCCL-bandwidth measurement.

Traffic is complete only for cleanly closed sessions. Failed reports retain lower bounds and cannot establish savings.

| Run | Status | Steps | Monitor loss | Application bytes | Compute fraction |
|---|---|---:|---:|---:|---:|
| fixture-resumed | complete | 2 | 0.6640157625079155 | 2408273 | None |
| fixture-uninterrupted | complete | 2 | 0.6640157625079155 | 2134829 | None |

Memory: per-process CUDA allocator peaks and RSS peaks are in each report; sampled aggregate RSS is in the supervisor ledger. RSS sums double-count shared pages and sampling misses transient peaks. CPU evaluator and monitoring time remain included.

Peer tensor staging counts exclude hashing, checkpoint copies and validation synchronization. They are separate from application communication and must not be added to network bytes.

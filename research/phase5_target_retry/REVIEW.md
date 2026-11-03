# Independent review of the authorized restart

The user explicitly requested restarting the failed work. This authorizes a separate retry of the OS-pressure-censored C32 seed-5 attempt, superseding its earlier no-retry restriction for this one restart. It does not authorize changing training settings, deleting the original interruption, rerunning successful arms or renting GPUs.

The parent reviewed the proposal, external orchestration wrapper, recovery analysis and six focused regressions. Numerical/runtime source remains exactly `8b9614a`. Scoped routing changes only allocation, records and time-accounting destinations; it restores module attributes on exit. The new freeze separately binds the wrapper, analysis and proposal, and the unchanged original evidence. Checkpoint/source validation remains strict. The retry starts from scratch for complete clean-run counters, with unchanged Q, seed, data, schedule, masks, grid and maximum steps.

The parent requested coverage of actual CLI analysis, pre-report interruption handling and deterministic prefix reconstruction. Tests cover these cases along with single-slot consumption, resource preflight, active time limit, routing restoration, historical immutability and exact once-only checkpoint selection. No measured training is permitted until the independent test run and freeze approval are recorded.

The original primary comparison remains historically incomplete. A separate recovery-amended comparison may fill its missing endpoint; it must be labeled as an amendment on already-seen seeds/data/holdout. Failed-attempt overhead is retained. Its lost partial counters prevent exact failure-inclusive byte accounting or a failure-inclusive savings pass; lower bounds must not be presented as exact savings.

## Pre-run approval

The parent independently ran all six orchestration regressions: passed in 18.070 seconds. The implementer independently passed the same six tests. Runtime diff against `8b9614a` is empty. The wrapper/configuration freeze is approved before the sole measured retry.

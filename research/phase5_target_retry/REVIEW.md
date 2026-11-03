# Independent review of the authorized restart

The user explicitly requested restarting the failed work. This authorizes a separate retry of the OS-pressure-censored C32 seed-5 attempt, superseding its earlier no-retry restriction for this one restart. It does not authorize changing training settings, deleting the original interruption, rerunning successful arms or renting GPUs.

The parent reviewed the proposal, external orchestration wrapper, recovery analysis and six focused regressions. Numerical/runtime source remains exactly `8b9614a`. Scoped routing changes only allocation, records and time-accounting destinations; it restores module attributes on exit. The new freeze separately binds the wrapper, analysis and proposal, and the unchanged original evidence. Checkpoint/source validation remains strict. The retry starts from scratch for complete clean-run counters, with unchanged Q, seed, data, schedule, masks, grid and maximum steps.

The parent requested coverage of actual CLI analysis, pre-report interruption handling and deterministic prefix reconstruction. Tests cover these cases along with single-slot consumption, resource preflight, active time limit, routing restoration, historical immutability and exact once-only checkpoint selection. No measured training is permitted until the independent test run and freeze approval are recorded.

The original primary comparison remains historically incomplete. A separate recovery-amended comparison may fill its missing endpoint; it must be labeled as an amendment on already-seen seeds/data/holdout. Failed-attempt overhead is retained. Its lost partial counters prevent exact failure-inclusive byte accounting or a failure-inclusive savings pass; lower bounds must not be presented as exact savings.

## Pre-run approval

The parent independently ran all six orchestration regressions: passed in 18.070 seconds. The implementer independently passed the same six tests. Runtime diff against `8b9614a` is empty. The wrapper/configuration freeze is approved before the sole measured retry.

## Measured retry and exact checkpoint review

The preflight recorded normal pressure twice, 30.07 seconds apart, with unchanged swap-out counts. The sole retry completed without a guard event. The parent independently verified all original-prefix losses/full-state hashes at steps 0, 160 and 352, the exact scheduled monitor prefix, first-two-Q stopping rule, cumulative estimated training FLOPs, tensor/snapshot payload arithmetic and category byte totals. The selected step-1888 checkpoint's file sizes/SHA, state hash and frozen runtime source all matched. Parent test gate `5831f8e` was committed before the once-only test.

The retry attained Q at step 1888 (qualifying losses 2.0498443320 and 2.0227153338), with 1,090,401,330 application bytes through confirmation and 1,090,613,699 through complete stop. The exact checkpoint's once-only test completed with loss 2.0648821312. No additional training attempt or replacement test occurred.

## Independent amended analysis

The parent recomputed all three per-seed C32-to-best-D ratios directly from recorded stopping observations, independently of the analysis functions. Ratios are 0.5033949349, 0.4755677999 and 0.5888695750 under common accounting (median 0.5033949349); favorable-baseline ratios are 0.5258269455, 0.4966942940 and 0.6152016984 (median 0.5258269455). Both satisfy the unchanged median<=0.80 and every-ratio<1 requirements.

The parent separately recomputed three-seed stopping-model quality differences. The one-sided descriptive upper values are −0.0058762372 nats/target byte against D8 and 0.0010048709 against D32, both below 0.02; every individual difference is below 0.04. Seed-5 C32 is slightly worse than D32 by 0.0014071260, within the tolerance, so the result must not claim every combined model is better than every baseline. The recovery-amended clean-run screen passes. The original unamended study remains incomplete, and exact failure-inclusive traffic remains unavailable.

## Closure and preservation

The parent independently verified all ten new indexed artifacts, the retry checkpoint/source/wrapper/round log, the unchanged target-study evidence, and both earlier historical evidence packages against their retained source. The original ledgers and reports are unchanged. The new ledger is closed at 2234.053 active seconds (0.621 hours), within its two-hour limit, with its single attempt used. No paid resources were used.

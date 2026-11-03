# Exploratory Phase 5 follow-up at matched training compute

The combined method's local steps are cheaper than full-model DiLoCo's. This follow-up asks whether spending the same estimated training compute on more combined steps improves the quality/communication trade-off. The original Phase 5 findings remain unchanged.

Design: [FLOP_MATCHED_PROPOSAL.md](../phase5/FLOP_MATCHED_PROPOSAL.md). Independent review: [FLOP_MATCHED_REVIEW.md](../phase5/FLOP_MATCHED_REVIEW.md). Implementation tests passed; measured runs require the reviewed `freeze.json` in this directory.

The fixed common training budget is 17,894,645,301,248 estimated FLOPs, the original 2,048-step D32 endpoint cost. C8 trains for 3,032 steps and synchronizes every eight steps; C32 trains for 3,008 steps and synchronizes every thirty-two. Both stop at the last complete synchronization round below the budget. They use 99.8981% and 99.0629% of it respectively. Retained D8 endpoints use 0.04387% more compute than this lower budget.

The estimate includes structural matrix forward/backward, approximate native AdamW and outer aggregation work. It omits the terms listed in the proposal and is not a hardware-operation measurement. Seventeen full-model monitor evaluations cost an additional 6,279,242,186,752 estimated FLOPs for every completed run, including the retained baselines. Test evaluation is separate.

Six fresh runs use seeds 1–3, unchanged peak LR 0.001, masks, data order and optimizers. Warmup and cosine decay follow cumulative training compute. Monitoring occurs at seventeen predefined compute fractions rounded down to complete rounds. Q is unchanged; two consecutive scheduled evaluations must meet it, and costs are taken from the second evaluation record. C8 consumes 48.046875% more training targets than its original run; C32 consumes 46.875% more.

This uses the six remaining attempts in the original forty-attempt ledger. The step cap alone is amended for these six settings; the 24-active-hour study cap, two-hour attempt cap, 10 GiB project ceiling, OS-pressure and swapping stops remain. Failed attempts are retained without retries. Commands share `research/phase4/ledger.json`; close the active session after work ends. No paid resources are involved.

The original official test and these seeds have already been seen. Results are exploratory, even after a new freeze. The original D endpoints and test losses are reused without re-evaluation. The reviewer must select the exact new complete C checkpoints in `test_gate.json` before once-only evaluation of those checkpoints. A failed test attempt cannot be repeated. No selection or retuning based on test outcomes.

## Reproduction

Use the existing pinned `.venv` environment and prepared `.phase4/data`. The training source and runtime must exactly match this addendum's freeze. Original source revision `58304d7` and each historical attempt's saved source remain the references for original checkpoints; new code does not relax their provenance checks.

The reviewer creates and approves the immutable freeze after reviewing source/tests. Subsequent commands do not recreate it:

```sh
.venv/bin/python -m unittest discover -s tests_training -v
.venv/bin/python -m osp_training.flopmatch run --arm C8 --seed 1
.venv/bin/python -m osp_training.flopmatch run --arm C32 --seed 1
.venv/bin/python -m osp_training.flopmatch run --arm C32 --seed 2
.venv/bin/python -m osp_training.flopmatch run --arm C8 --seed 2
.venv/bin/python -m osp_training.flopmatch run --arm C8 --seed 3
.venv/bin/python -m osp_training.flopmatch run --arm C32 --seed 3
```

Run attempts sequentially and inspect each completion or resource stop before continuing. The allocation gate enforces the order, exact settings and shared caps. There is no addendum resume/retry allocation. A hard interruption must be reconciled explicitly; it charges the full run's step allowance and marks communication accounting incomplete.

Reports live in `results/`; checkpoints, exact source copies and round logs live in ignored `.phase5_flops/runs/`. After the reviewer records a `test_gate.json` with status `approved for once-only exploratory test`, its selected endpoint list and the addendum freeze SHA, evaluate each selected ID once:

```sh
.venv/bin/python -m osp_training.flopmatch test --id SELECTED_ATTEMPT_ID
.venv/bin/python -m osp_training.flopmatch analyze
```

The test command opens the shared active-time session. It reuses the pinned existing test artifact and checks its manifest hash; it does not redownload or rewrite it. Analysis writes a separate `analysis.json` and retains all available seed comparisons even when another seed is censored. C32 versus both D8 and D32 remains primary; C8 is secondary. Incomplete original D target attainment remains a limitation on the best-D communication comparison.

Exact sender application-protocol accounting includes explicit headers, controls, acknowledgments, scalar exchanges, snapshots and checkpoint/STOP messages. Multiprocessing bootstrap traffic and physical WAN bytes remain unmeasured. Socket-blocked time includes sequential scheduling idle and must not be described as pure network latency. RSS sums may double-count shared pages; their sampled maxima do not bound temporal peaks. This addendum does not repeat the resource-censored concurrent profiling probes or establish a joint memory claim.

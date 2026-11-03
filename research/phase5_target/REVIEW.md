# Independent review: communication to the same quality target

Status: implementation, all nine training outcomes and all nine once-only tests independently reviewed; primary screen incomplete.

The user authorized necessary local follow-up experiments to address the unresolved central question. The parent reviewed the Astra implementer's audit and approved a separately bounded fresh-seed study. The historical forty-attempt ledger remains exhausted and unchanged; the new allocation is nine attempts and six active hours, with no paid resources.

## Design review

Fresh paired seeds 4–6 for D8, D32 and primary C32 avoid selectively repairing only earlier baseline misses. All arms use the same compute clock, warmup/decay rule and learning-rate floor, and the same desired monitoring compute fractions. B is the learning-rate horizon; 2B is the maximum training allowance. The parent independently checked maximum steps 4,088 / 4,096 / 6,048 and all thirty-three possible monitoring points from the exact per-step FLOP formula. An additional complete synchronization round would exceed the allowance. Data, evaluation compute and observed laptop time remain separate reported costs.

Each run stops at its first two consecutive scheduled values below the original Q. The saved stopping model, rather than a later fixed-cap model, receives the once-only quality safeguard. Both bytes through the confirming evaluation and realizable stop costs including checkpoint/shutdown are retained. Exact source checkpoint loading is unchanged; no historical-state migration or retrospective result replacement is needed.

The original primary byte thresholds, both baseline comparators, common and favorable-baseline accounting policies, and paired quality margins remain unchanged. All baselines must attain the target and all stopping models must pass the quality safeguard to support a positive screen. Nonattainment, incomplete accounting, quality failure and numerical/protocol failures remain visible and cannot be converted into success. The predeclared cap will not be increased based on outcomes.

The new seeds have not been used for measured training, but the model/corpus/holdout and target are informed by previous studies. Results therefore remain a local replication with a previously seen holdout, not broad independent confirmation. The scope is communication at comparable quality, not a new memory or network-throughput study.

## Implementation review

The parent independently ran all 57 training/process tests: passed in 59.982 seconds. The implementer also passed the same suite. Review covered separate-ledger routing, the B schedule versus 2B cap, held learning-rate floor, exact grids, native/process parity beyond the schedule horizon, strict checkpoint reload, immediate second-crossing stop, variable-step once-only test selection, censored endpoint ineligibility, hard interruption accounting and incomplete/failed analysis outcomes. The parent found and returned one pre-report interruption issue; it was fixed and regression-tested. The original ledger and evidence hashes remain unchanged.

An independent standard-library checker recomputes FLOPs, grid/stopping identity, tensor/snapshot payloads, cumulative byte policies and final paired decisions without importing the training implementation. No measured run or new holdout access occurred before approval.

## Training outcomes and test gate

Source `8b9614a` was frozen and approved in `474cade` before measured training. All nine slots were consumed in the fixed order. Eight attempts attained the original target with complete accounting. C32 seed 5 was resource-censored at 544 completed/consumed steps when the OS memory-pressure guard stopped execution during evaluation. Its last complete saved model is at step 352; retained traffic is a lower bound. The parent reviewed the event, required normal-pressure recovery checks before continuing, and approved no retry or replacement. Subsequent allocations completed. This missing combined endpoint prevents the prespecified three-seed primary screen from passing.

The parent independently checked all nine reports for frozen source, complete-run grid/cap/FLOP arithmetic, first-confirmed-Q stopping identity, tensor/snapshot payloads, cumulative accounting and data consumption. The parent verified every selected checkpoint file's size/SHA, full-state hash, step and runtime source, then approved `test_gate.json` before new holdout access. Eight exact target-stopping models are selected; the censored seed-5 model is diagnostic only and cannot establish target-quality equivalence. All nine tests are once-only with no replacement.

## Final evidence review

All nine selected tests completed once, including the explicitly ineligible diagnostic checkpoint. The parent independently reran the arithmetic/provenance/accounting checker after tests and analysis: all nine reports and the final analysis passed. The frozen analysis correctly returns `incomplete`, retains seed 5 in every comparison, and computes no substituted two-seed primary pass or confidence bound.

For seeds 4 and 6, C32-to-best-D confirming-evaluation byte ratios are 0.5033949349 and 0.5888695750 (49.66% and 41.11% less). Under the favorable full-baseline snapshot policy they are 0.5258269455 and 0.6152016984 (47.42% and 38.48% less). Completed-stop costs preserve the same direction. Both successful C32 stopping models also have lower seen-test loss than both corresponding D stopping models: C32-minus-D32 is −0.0201929787 and −0.0150500562 nats/target byte; C32-minus-D8 is −0.0354996524 and −0.0337156706. These are individual observed results, not a complete prespecified three-seed quality safeguard.

This bounded study supplies promising local evidence but does not finish the requested research question: one combined target endpoint is missing because of OS memory pressure, not an observed convergence failure. No retry was permitted by the prospective plan. The missing evidence is explicit, the original studies remain immutable, and no GPU rental or Phase 6 work occurred. A new experiment would need a separately declared protocol; this study cannot be retrospectively converted into a pass.

## Final integrity and closure

The parent independently verified all 30 new retained artifacts and nine local checkpoint/source/round-log packages, plus the original 50-artifact/23-attempt and FLOP-follow-up 34-artifact/six-attempt packages against their saved historical source. Historical ledger/index hashes are unchanged. All four PNG plots were visually inspected; they retain the censored observation and label the primary comparison incomplete. No runtime source changed after its approved freeze. The new ledger is closed at 5840.648 charged active seconds (1.622 hours), with all nine slots used, below the six-hour ceiling.

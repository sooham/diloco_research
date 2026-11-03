# Independent review: communication to the same quality target

Status: design and implementation approved; measured experiments pending.

The user authorized necessary local follow-up experiments to address the unresolved central question. The parent reviewed the Astra implementer's audit and approved a separately bounded fresh-seed study. The historical forty-attempt ledger remains exhausted and unchanged; the new allocation is nine attempts and six active hours, with no paid resources.

## Design review

Fresh paired seeds 4–6 for D8, D32 and primary C32 avoid selectively repairing only earlier baseline misses. All arms use the same compute clock, warmup/decay rule and learning-rate floor, and the same desired monitoring compute fractions. B is the learning-rate horizon; 2B is the maximum training allowance. The parent independently checked maximum steps 4,088 / 4,096 / 6,048 and all thirty-three possible monitoring points from the exact per-step FLOP formula. An additional complete synchronization round would exceed the allowance. Data, evaluation compute and observed laptop time remain separate reported costs.

Each run stops at its first two consecutive scheduled values below the original Q. The saved stopping model, rather than a later fixed-cap model, receives the once-only quality safeguard. Both bytes through the confirming evaluation and realizable stop costs including checkpoint/shutdown are retained. Exact source checkpoint loading is unchanged; no historical-state migration or retrospective result replacement is needed.

The original primary byte thresholds, both baseline comparators, common and favorable-baseline accounting policies, and paired quality margins remain unchanged. All baselines must attain the target and all stopping models must pass the quality safeguard to support a positive screen. Nonattainment, incomplete accounting, quality failure and numerical/protocol failures remain visible and cannot be converted into success. The predeclared cap will not be increased based on outcomes.

The new seeds have not been used for measured training, but the model/corpus/holdout and target are informed by previous studies. Results therefore remain a local replication with a previously seen holdout, not broad independent confirmation. The scope is communication at comparable quality, not a new memory or network-throughput study.

## Implementation review

The parent independently ran all 57 training/process tests: passed in 59.982 seconds. The implementer also passed the same suite. Review covered separate-ledger routing, the B schedule versus 2B cap, held learning-rate floor, exact grids, native/process parity beyond the schedule horizon, strict checkpoint reload, immediate second-crossing stop, variable-step once-only test selection, censored endpoint ineligibility, hard interruption accounting and incomplete/failed analysis outcomes. The parent found and returned one pre-report interruption issue; it was fixed and regression-tested. The original ledger and evidence hashes remain unchanged.

An independent standard-library checker recomputes FLOPs, grid/stopping identity, tensor/snapshot payloads, cumulative byte policies and final paired decisions without importing the training implementation. No measured run or new holdout access occurred before approval.

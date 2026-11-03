# Communication to the same quality: fresh paired local study

This separately bounded study asks whether C32, the combined overlapping-subnetwork method synchronizing every 32 local steps, reaches the same full-model quality with less communication than both full-model DiLoCo baselines: D8 synchronizes every 8 steps and D32 every 32. All use four workers. Earlier studies remain unchanged.

The approved [proposal](PROPOSAL.md) fixes nine fresh runs at seeds 4–6. They share a compute-based learning-rate schedule and observation grid, stop at the first two consecutive observations meeting the original Q, and retain the second-crossing checkpoint. The training cap is twice the original D32 budget; the learning rate reaches its floor at the original budget and stays there. There is no tuning, retry allocation or promise of success.

The new [ledger](ledger.json) allows nine attempts and six active hours including preparation, independent review and final tests. Two-hour per-attempt and 10 GiB resource guards remain. The original forty-attempt ledger is closed and immutable. The official holdout was already examined, so this is a prospective local replication with new seeds on a previously examined corpus and holdout.

Implementation and configuration require parent review before any training. Test access separately requires the parent to select exact stopping checkpoints. See [REVIEW.md](REVIEW.md) for those gates and independent checks.

## Execution and reproduction

Use the pinned existing `.venv`, prepared `.phase4/data`, and pinned `.phase5/data` official-test artifact. Exact source/runtime validation remains mandatory. Historical checkpoints must be loaded with their retained historical source; this study starts every run from scratch.

```sh
.venv/bin/python -m unittest discover -s tests_training -v
.venv/bin/python -m osp_training.targetstudy freeze
```

Freeze creation does not approve or launch runs. After reviewer approval, execute these commands sequentially, stopping for review on any numerical/protocol failure:

```sh
.venv/bin/python -m osp_training.targetstudy run --arm D8 --seed 4
.venv/bin/python -m osp_training.targetstudy run --arm D32 --seed 4
.venv/bin/python -m osp_training.targetstudy run --arm C32 --seed 4
.venv/bin/python -m osp_training.targetstudy run --arm D32 --seed 5
.venv/bin/python -m osp_training.targetstudy run --arm C32 --seed 5
.venv/bin/python -m osp_training.targetstudy run --arm D8 --seed 5
.venv/bin/python -m osp_training.targetstudy run --arm C32 --seed 6
.venv/bin/python -m osp_training.targetstudy run --arm D8 --seed 6
.venv/bin/python -m osp_training.targetstudy run --arm D32 --seed 6
```

Each report and its source/configuration hashes are retained under `results/`. Large exact-source snapshots, full selected checkpoints and round logs remain locally under `.phase5_target/runs/`. New attempts consume a fixed slot even when they fail; no resume or retry is allocated. Reconcile a dead process explicitly with `targetstudy reconcile --id ID`; this conservatively charges its full step allowance and preserves incomplete traffic accounting.

After all runs and the parent checkpoint gate:

```sh
.venv/bin/python -m osp_training.targetstudy test --id SELECTED_ID
.venv/bin/python -m osp_training.targetstudy analyze
.venv/bin/python research/phase5_target/review_checks.py
.venv/bin/python -m osp_training.targetstudy close
```

Test each selected ID only once. Censored/nonattaining checkpoints may be reported but cannot pass the quality safeguard. Always close the active session when work ends; preparation and review time count. The ledger was initialized once from the branch timestamp minus a conservative fifteen-minute preparation allowance and must never be reset.

## Measurement boundaries

The primary costs end at the second qualifying monitor evaluation. Reports separately retain realizable stopping costs including checkpoint, inspection and STOP traffic, plus any test/reload cost. Both the common evaluation policy and the favorable full-baseline policy removing baseline snapshot traffic are reported. Training, monitor and test FLOPs are separate structural estimates; omitted non-matrix arithmetic and runtime work remain disclosed. Extra data consumed by the smaller worker models is reported.

Communication is measured application-protocol traffic over local direct worker sockets. Multiprocessing bootstrap traffic and physical WAN bytes are unmeasured. Sampled RSS can double-count shared pages and miss temporal peaks; no memory improvement is claimed. Nonattainment, failed accounting or an incomplete quality safeguard cannot pass the primary screen, regardless of per-message savings.

# Running and verifying the 10,000-update extension

The [published Stage E plan](https://github.com/sooham/diloco_research/blob/17dd135d7fa8b2a3f3aeda49a0e73cbcb8baf239/osp_gpu/RESEARCH_PLAN.md#stage-e) and [machine-readable protocol](protocol.json) define the experiment. The earlier A–D source freeze uses its original plan file. The extension has a separate clock, data cache, ledger and calibration. Run all commands from the repository root.

## Order and preparation

Complete C before any further training. On this machine D and its holdouts run first to respect the A–D deadline. The protocol, five calibration steps, thresholds, H400 challenge and coverage grid were published before D began. E never modifies the D selection. It uses no holdout examples for scoring.

Run the metadata preview and CPU tests with the project's Blackwell Python and a plotting environment containing Matplotlib and NumPy. These commands construct no model and start no clock.

```sh
make stress-e-preview
make stress-e-test REPORT_PYTHON=/tmp/stage-b-plot-env/bin/python
make stress-e-plan
```

The source for a fresh command must match the plans. The runner uses the completed screens under `.stress` for timing and hardware checks. Keep the training checkout and its Git HEAD unchanged for command continuity. For the published results the base revision is `d819ad2`, with the exact source file hashes in the matrices. Reproduce the analysis offline from a published report checkout without the GPU host.

Review the projections and available disk after C. A matching H200 run supplies H400 timing estimates. The projection retains startup and save costs once. It adds warm computation per extra step and synchronization per extra round, and adjusts for changes in observation count. The projection has no effect on quality comparisons. Allow at least 10 GiB spare in addition to checkpoint and cache payloads.

The following starts the independent 18-hour wall clock. It includes preparation, gaps, training, publication and final verification. All 24 jobs share this allocation. E uses one weights-only training session per job. The outer deadline limits each job to the remaining time. No job can extend the clock.

```sh
make stress-e-prepare
```

The full prepared C4 cache is read-only. The bounded cache under `.stress-e/c4` uses the first four English training shards. The importer checks source receipts and hashes. The runner verifies the data again, checks validation selection and tokenizer identity against the screens, and requires at least 640,000 usable 1,025-ID segments. All E runs use the same expanded cache with data cycling disabled and begin from seed 101 at step zero.

## Sequential runs

Run one four-GPU job at a time, first 150M and then 400M. Within each size use slots 01 through 12 in order. The exact first command is

```sh
make stress-e-run E_SLOT=E-150M-01 STRESS_EXECUTE=1
```

For each size the first four jobs use full DiLoCo H50, H100, H200 and H400. The next four use 75% coverage in the same order and the last four use 50%. After slot 04 the runner freezes the five targets, their four source losses and all reference report hashes. Publish and check this record before slot 05. Training continues to 10,000 updates. The runner verifies completed evidence on reentry and refuses to reuse an unsettled allocation. Each completion exports the sanitized logs and native TensorBoard events under the scale's report folder. The operator publishes these artifacts between jobs.

Use `E_REPORT_DIR` to override the default `osp_gpu/reports/stress_e`. The raw writer directory is `.stress-e/tensorboard`. Observe without altering the run.

## Analysis

After the corresponding size finishes, run the report and its independent checks. The plot environment needs no CUDA, training data or checkpoints. Run the tensor verification once, after both sizes finish, on the original training host.

```sh
for scale in 150M 400M
do
    make stress-report-e E_SCALE="$scale" REPORT_PYTHON=/tmp/stage-b-plot-env/bin/python
    make stress-verify-e E_SCALE="$scale" REPORT_PYTHON=/tmp/stage-b-plot-env/bin/python
done
make stress-e-verify
```

The table generator separates complete missed targets, missing trajectories and qualifying pairs. It checks all 25 trained observations of each full-model reference as single-observation anchors. For each pair of trajectories it compares the latest observed loss over the range where both can buy a trained observation and neither has exhausted its budget. The available view permits a capped arm that underspends. The restricted view requires each trajectory to reach the spending limit. At Q4 the cheapest eligible interval is the comparison baseline. A missing reference makes that comparison partial. Use the fixed threshold and the separate loss matching diagnostic together.

# Operator runbook

## Before any rental

Read the [design](DESIGN.md) and [review](REVIEW.md). The user controls provider selection, cost decisions and rental shutdown. Phase 6 preparation does not provision or execute GPU jobs. Keep the original historical study ledgers intact.

The candidate screenshot rates were approximately $0.563/hour for one GPU and $2.163/hour for the four-GPU machine, plus bandwidth/storage and other provider charges. At the job-time limits alone, that is about $0.094 for A, $1.082 for B and $2.163 for C, approximately $3.34 total. These are arithmetic illustrations from user-supplied listings, **not current quotes or a spending cap**. Installation, transfer, preflight, idle rental time and billing increments add cost. No cost confirmation is needed to finish preparing this package.

The environment is Python 3.12.12, Torch 2.9.1+cu126, and [exact dependency pins](requirements.cuda.lock), with an official SHA-256-pinned Torch wheel and [digest-pinned Python base image](environment_manifest.json). Official wheel metadata/version availability was checked without downloading CUDA wheels. The Linux image has not been built or tested on the local Mac. Build it on an ordinary Linux x86_64 host before starting GPU billing where practical:

```sh
docker build --platform linux/amd64 -t osp-phase6 research/phase6
```

Mount the prepared repository; the image does not copy large local checkpoints into itself. Preserve `.phase4/data/manifest.json`, train/tune/monitor `.bin` files and the dataset attribution/license manifest. They are already available locally. Verify before transfer:

```sh
.venv/bin/python -c "from osp_gpu.contract import verify_data; print(verify_data('.phase4/data'))"
.venv/bin/python -m unittest discover -s tests_gpu -v
.venv/bin/python -m osp_gpu.pilot dry-run --root .phase6-local
```

The dry-run directory must be new. It is a bounded CPU residual fixture, not a language-model experiment. Historical simulator reproduction uses the original Python 3.14 interpreter; training fixtures use `.venv` Python 3.12. Do not rewrite historical float traces because a different interpreter formats a value differently.

`freeze.json` must match the checked-out source/configuration/environment and `technical_approval.json` must approve its SHA-256. The reviewer writes the approval after local checks. No GPU numerical gate can be approved from local CPU evidence alone. A code/config change invalidates the freeze and requires renewed technical review before a new pilot package.

## Single-GPU Stage A

After the user starts the chosen single-GPU machine, mount the checkout with its prepared data and enter the pinned environment:

```sh
docker run --rm -it --gpus device=0 -v "$PWD":/workspace -w /workspace osp-phase6
python -m osp_gpu.pilot preflight --gpus 1
bash research/phase6/launch.sh A
```

Preflight is read-only metadata/availability checking: exact visible GPU count/version, actual VRAM/free VRAM, available host RAM, workspace storage, `nvidia-smi`, topology, P2P access and NCCL build metadata. Each external command has a 15-second timeout. It performs no training or NCCL collective benchmark. A 48 GB listing is not trusted. If hardware does not meet the [fixed minima](DESIGN.md), stop and select/review hardware before running; do not silently lower the limits.

A must finish within ten minutes and pass CPU/GPU state tolerance, tied-weight/ownership/native-Adam device checks, and exact GPU interrupted/uninterrupted continuation. On failure, collect the logs and terminate the rental. Do not debug unrelated code while billed hardware sits idle.

After A, collect the artifacts, copy them to local storage, and **terminate the single-GPU rental in the provider interface**. Verify the provider reports that the instance is terminated/destroyed and GPU billing has stopped. A shell exit, container exit, `Ctrl-C`, process timeout or empty `nvidia-smi` process list does not prove billing stopped. Storage charges may remain until the user handles retained volumes.

## Four-GPU Stages B and C

Copy the same frozen checkout, dataset and **entire `.phase6/` directory** (including A's ledger and proof checkpoints) to the four-GPU machine. Relative checkpoint paths make this portable. Do not start a new ledger. These four GPUs must be on one machine; the code uses local AF_UNIX sockets.

```sh
docker run --rm -it --gpus all -v "$PWD":/workspace -w /workspace osp-phase6
python -m osp_gpu.pilot preflight --gpus 4
bash research/phase6/launch.sh B
bash research/phase6/launch.sh C
```

Run C only after B completes successfully. The code enforces the A/B artifact and supervisor gates. B-C32 automatically pauses at step 32 and resumes, charging both sessions to its ten-minute allocation. Each other B/C allocation has at most one optional clean continuation. No failing allocation is rerun. Reinvoking a stage validates/skips completed arms and advances only unused allocations.

To stop cleanly, press `Ctrl-C` once in the foreground launcher. It asks the controller to finish its current complete synchronization round, save and exit. The global deadline remains active. The report and ledger must both say `paused` before a continuation is eligible. Resume the named allocation, then continue the remaining stage:

```sh
python -m osp_gpu.pilot launch --stage C --id C-D32 --resume
bash research/phase6/launch.sh C
```

The continuation uses the unspent original time and remaining original steps. A second pause cannot create a third session. A timeout, OOM, worker death, corruption, nonfinite state or source/config/data mismatch stops the allocation. Failed/interrupted counters can be incomplete; do not relabel a failed job as complete to continue. If the supervisor itself was killed, collect the process list/logs and ensure its job is stopped, then `python -m osp_gpu.pilot reconcile` conservatively consumes its reservation and marks it failed. It does not grant another attempt.

The supervisor kills the entire child process group on timeout/RSS failure, including worker/evaluator grandchildren. That stops training only. After the last completed stage or any failure, **collect results and terminate the rental in the provider UI; verify billing stopped**. Never leave a GPU rental running while reviewing plots locally.

## Collect and analyze locally

```sh
python -m osp_gpu.pilot analyze
bash research/phase6/collect.sh phase6-artifacts.tar.gz
```

Copy the archive off the machine before destroying it. It contains source, environment/config/freeze/review files, dataset manifests/prepared data, complete operational ledger, reports, logs and checkpoints. Confirm the archive exists and can be listed with `tar -tzf phase6-artifacts.tar.gz`. The archive is not a provider upload or external message.

The analyzer writes `.phase6/REPORT.md`, `summary.csv`, `analysis.json`, and per-stage SVG curves. It joins report state with the supervisor ledger, preserves failed allocations, marks lower-bound bytes, and never declares a quality pass. Keep original raw reports/checkpoints. Report total application bytes alongside training payload, compute fraction, monitoring compute, data exposure, whole-job time, memory, CPU-evaluator cost and peer-staging counters.

Stage C is one seed at a modest size on already-seen data. Its output decides whether another experiment is worth designing. It does not finish the central scientific question or authorize the deferred overlap sweep, larger matrix, fresh target calibration, additional paid attempts or multi-machine work.

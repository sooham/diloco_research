# GPU pilot: progress summary

Updated 3 November 2026. **Preparation is complete and the single-GPU correctness test passed. Four-GPU testing is still pending.** In the project roadmap, preparation is Phase 6 and running the pilot is Phase 7. This summary covers both the preparation leading into this run and everything completed during Stage A.

## Purpose

Our research question remains: **OSP means smaller updates. DiLoCo means less frequent updates. Can we combine them without losing model quality?**

This pilot first checks that our GPU implementation behaves correctly, then will test a larger model on four GPUs. The single-GPU test alone does not answer the research question.

## Preparation completed

- Prepared and reviewed the GPU runtime, fixed experiment configurations, dependency lock, hardware checks, bounded launcher, persistent attempt/time ledger, checkpoint handling and reporting tools.
- Validated the implementation locally before paid execution, including CPU equivalence, parameter ownership, checkpoint continuation, provenance checks and failure cleanup.
- Froze the package at source revision `9dcfe5a`. The GPU run used that unchanged source and its approved configuration and tolerances.
- Defined three stages: A for single-GPU correctness, B for four-GPU correctness, and C for a larger-model pilot. The full package allows seven allocations totaling 100 supervised job minutes, with no fresh retries. Those limits cover jobs, not the entire rental bill.
- Preserved historical Phase 4/5 code, experiment ledgers and research results.

## Hardware and setup

The first rental, an Ontario RTX 4080 SUPER instance, had only 32 GiB of allocated disk. It could not accommodate the dependencies while retaining the required 30 GiB free space. Read-only preparation checks identified this before installation or training; no test attempt was consumed.

After the proposed Sweden offer became unavailable, the user authorized the replacement Ireland RTX 4090 rental. Instance `59024541` provided approximately 24 GB VRAM and an actual 80 GiB disk allocation. Its quoted rate was about $0.4222/hour including the selected storage, plus bandwidth; this is not a measured final bill.

SSH access, GPU availability, disk space and RAM were checked. The exact Python 3.12.12 and Torch 2.9.1+cu126 environment was installed with the frozen dependencies. Dependency validation and hardware preflight passed; approximately 73.75 GiB disk remained free after installation.

The rental was an existing Ubuntu container, so an isolated Python environment was used instead of nested Docker. This adaptation was reviewed; source, numerical tolerances and resource requirements stayed unchanged. The originally proposed Docker image itself remains untested.

Only the frozen project source and prepared train/tune/monitor data were transferred. API keys, private SSH keys and the official test split were not transferred.

## What ran

The subagent executed the frozen Stage A allocation, and the parent independently reviewed its outputs.

| Setting | Value |
|---|---|
| Full language model | 1,239,040 parameters; six blocks |
| Parameters per OSP worker | 842,496; four of six blocks |
| Block selection | Two shared endpoint blocks plus two of four interior blocks: 50% interior coverage |
| Method | C8: OSP + DiLoCo, synchronizing every eight local steps |
| Workers | Four logical workers, trained sequentially on one physical GPU |
| Seed / learning rate | 7 / 0.001 |
| CPU reference | 16 steps |
| Uninterrupted GPU trajectory | 16 steps |
| Restarted GPU trajectory | Eight steps, save/reload, then eight more |
| Total GPU steps across both trajectories | 32 |

These are global step positions across the logical workers, not 32 independent experiments.

## Results and independent review

| Check | Outcome |
|---|---|
| GPU versus CPU state | Passed relative tolerance `1e-4` and absolute tolerance `1e-5` |
| Restarted versus uninterrupted GPU state | Exactly equal |
| Parameter ownership, tied weights and optimizer placement | Runtime assertions passed |
| Attempt/time limit | One successful session, 27.9153 seconds out of 600; no retry |
| Frozen package integrity | Independently verified unchanged |
| Downloaded proof artifacts | All 19 ledger-bound hashes independently verified |

The state comparisons cover all four workers' parameters, outer anchor/momentum states and native AdamW optimizer states. The parent repeated both comparisons locally on the downloaded checkpoints; no second GPU run was needed.

Peak PyTorch allocation was 96,828,928 bytes per worker (about 92.3 MiB). Sampled aggregate process RAM peaked at 6,076,510,208 bytes (about 5.66 GiB). These are measurements of this small fixture, not requirements for larger experiments. The 28-second duration excludes provisioning, dependency installation and artifact transfers.

**What this establishes:** the tested tiny C8 GPU path agrees with its CPU reference and preserves training state across a checkpoint restart.

**What it does not establish:** correctness of every configuration, four-physical-GPU execution, better model quality, equal-quality communication savings, multi-machine performance or optimized NCCL communication. Stage A intentionally has incomplete communication accounting because it is a correctness fixture.

## Artifacts and rental status

- [Detailed results](README.md), [independent review](REVIEW.md), [raw report](evidence/report.json), [ledger](evidence/ledger.json) and [preflight](evidence/preflight-A.json) are retained in the repository.
- Full checkpoints and operational logs are backed up locally under `.phase6/`, with exported archives under `.phase6-remote/`. These large artifacts are not committed to GitHub. Archive hashes were verified after download.
- Results and review were pushed to the private GitHub repository in commit `b9b10e2`.
- At the final recorded check, no training processes remained and GPU utilization was 0%. No provider shutdown was performed by the agents. The user was notified that the rental could be terminated; its subsequent billing/shutdown state is not verified here.
- The existing ledger and proof checkpoints must be retained and carried into subsequent stages; do not reset the ledger or repeat Stage A.

## Remaining work

1. **Stage B — four-GPU correctness:** one worker per GPU, using the tiny model. Run D8, D32 and C32 for 64 steps each, checking actual holder synchronization, application-byte counters and the planned C32 checkpoint restart. Each arm has a ten-minute allocation.
2. **Stage C — larger-model pilot, after B passes:** use the 19,111,936-parameter model. Run D8/D32 for 512 steps and C32 for 736 steps under the frozen compute-budget schedule, with twenty minutes per arm. C32 holds 12,807,168 parameters per worker. The budgets are approximately matched within the fixed synchronization grid, not exactly equal FLOP totals.
3. Collect and review quality curves, application communication, memory, compute, data consumption and timing before deciding on further research experiments.

D means full-model DiLoCo; C means OSP combined with DiLoCo; 8 and 32 are synchronization intervals. The four-GPU transport is CPU-staged local peer communication on one machine, not a WAN test. The larger pilot has no calibrated equal-quality target and cannot by itself establish equal-quality communication savings. The overlap sweep remains deferred.

Neither Stage B nor Stage C has run. **Phase 7 is therefore only partially complete.**

# Persistent project context

## Central research question

The user has defined the project's central research question as:

> In DiLoCo-style infrequent synchronization, can overlapping subnetworks reduce total communication needed while preserving model quality?

In simple terms:

> **OSP means smaller updates. DiLoCo means less frequent updates. Can we combine them without losing model quality?**

Keep research, implementation and evaluation focused on answering this question. “Central” describes the project's focus, not a requirement for a centralized training architecture; the intended setting is decentralized training.

The combination's success is a hypothesis, not an established result. Evaluate total communication to a comparable full-model quality target, not just message size or bytes per synchronization. Report memory, compute, data consumed and elapsed time to expose trade-offs. Establishing feasibility and establishing research novelty are separate tasks.

Do not prematurely replace this question with a specialized scheduling, churn, ownership or checkpointing project. Such mechanisms are possible follow-ups only if evidence makes them necessary to answer the central question.

## Working constraints

- Follow the phases and completion gates in `PROJECT_PHASES.md`.
- Complete research design, implementation and local validation before renting GPUs. The user's later Phase 6 instruction authorizes the staged GPU pilot package; the user personally manages rentals and costs, so a monetary-cap approval is not a preparation blocker. No agent provisioning, spending or GPU execution is authorized by package preparation. Historical study caps remain unchanged.
- Start with fixed workers and fixed overlapping subnetworks. Do not assume decentralization requires fully asynchronous execution.
- Use the two user-supplied OSP manuscript versions identified in `research/phase1/OSP_EVIDENCE.md` as the authoritative project references, rather than substituting public SDP versions.
- Preserve the distinction between manuscript claims, verified source evidence, hypotheses and measured project results.
- Keep explanations plain and conceptually easy to follow.

## Project records

- `research/phase7_stage_a/README.md`: user-authorized single-GPU Stage A passed on the replacement Ireland RTX 4090 instance. Frozen source `9dcfe5a`, exact Python 3.12.12/Torch 2.9.1+cu126 dependencies in an isolated environment inside the existing Ubuntu container (reviewed adaptation; original Docker image untested). CPU/GPU state agreement passed at the frozen tolerance and interrupted/uninterrupted GPU states matched exactly. One allocation used 27.9153/600 seconds; no retry or B/C execution. Preserve the entire `.phase6/` ledger and proof checkpoints for later stages. This correctness fixture establishes no quality or communication savings. The earlier Ontario storage check used no allocation. User remains responsible for provider shutdown/billing.

- `research/phase6/README.md`: user-authorized preparation of a staged single-host GPU pilot: one-GPU tiny correctness, four-GPU tiny transport/restart checks, then a fixed 19.1M-parameter D8/D32/C32 single-seed pilot. New `osp_gpu` package preserves historical runtime source bytes. Source/config/environment/data freeze and technical review gate precede operator launches; GPU-specific correctness remains untested locally. Seven allocations total 100 supervised job minutes, with no fresh retries. The user handles rental costs and provider shutdown. The overlap sweep is deferred. This later instruction supersedes the historical records' statements that Phase 6 was unstarted/unauthorized, without changing those studies' evidence or caps.

- `EXPERIMENT_BACKLOG.md`: prioritized future experiment checklist, led by the user-requested C8/C32 fixed-interval overlap sweep. All entries are proposals, not run or spending authorization. Add approved plan/result/review links as work progresses; preserve phase gates and historical evidence.

- `research/phase5_target_retry/README.md`: completed user-authorized single fresh retry of the OS-pressure-censored C32 seed-5 run, with a separate one-attempt/two-active-hour ledger. Same runtime `8b9614a`, seed/configuration/Q/grid/schedule/cap; external orchestration source `7d144ab`, approved freeze `b538cd3`, exact once-only test gate `5831f8e`. Initial/160/352 model-state hashes and losses exactly reproduce the failed run. Retry attained Q at step 1,888 and its stopping checkpoint test completed. The separate recovery-amended three-seed comparison passes: C32/best-D median bytes-to-Q ratios 0.503395 common and 0.525827 favorable; quality upper bounds −0.005876 versus D8 and +0.001005 versus D32. Seed-5 C32 test loss is slightly worse than D32 within tolerance; do not claim every combined model improves quality. Original nine-run study remains historically incomplete and unchanged. Failed-attempt traffic is only partly retained, so failure-inclusive sums/ratios are lower bounds and cannot establish exact savings or a pass. This is an amendment on already-seen seeds/corpus/holdout, not a retroactive prospective result. No more retry slots, paid work or Phase 6 are authorized.

- `research/phase5_target/README.md`: completed user-authorized fresh-seed local follow-up, with separate nine-attempt/six-active-hour ledger. D8/D32/C32 seeds 4–6 use a common compute-normalized LR schedule that holds its floor after B, a 2B cap, and stop at the first two consecutive original-Q observations. All six D runs and C32 seeds 4/6 attained Q; C32 seed 5 was OS-memory-pressure-censored at step 544 (last checkpoint 352), with no retry. All nine selected once-only seen-holdout tests completed; the censored checkpoint is diagnostic/ineligible. C32 used 50.3%/58.9% of the cheaper D baseline's bytes to Q in seeds 4/6 (52.6%/61.5% with favorable baseline accounting), with lower observed test loss. The primary three-seed byte screen and quality safeguard remain incomplete; do not substitute a two-seed pass or call the resource censor a convergence failure. Source `8b9614a`, approved freeze `474cade`, test gate `a9393eb`. Original forty-attempt ledger and both historical evidence packages remain immutable. No paid resources or Phase 6.

- `research/phase2/README.md`: reviewed Phase 2 design overview; follow its protocol, experiment contract and Phase 3 handoff. Phases 3–5 are complete. Phase 5 is a reviewed bounded local combination study with an unsuccessful primary feasibility screen. Numerical screening thresholds are design defaults, not observed results or a financial budget.

- `research/phase5_flops/README.md`: completed, reviewed user-authorized exploratory FLOP-matched follow-up. Its freeze uses the original D32 budget of 17,894,645,301,248 estimated training FLOPs, fresh C8 at 3,032 steps and C32 at 3,008 across three paired seeds, compute-normalized learning rates, and seventeen monitor evaluations. All six runs and six once-only seen-holdout tests completed; all 40 LM attempts are now used. Both C arms attained Q in 3/3 seeds and had lower test loss than both paired D baselines. C32 used about 15% fewer endpoint training/monitoring application bytes than D32, with about 47% more training data; the original all-seed best-D bytes-to-Q comparison remains incomplete due to retained baseline misses. See its RESULTS.md and the FLOP_MATCHED_REVIEW.md in phase5. Original 40-attempt/24-hour caps remain. Source is `f21eb7f`. Preserve original Phase 5 reports and source snapshots; historical exact-source checks/loaders require historical code. Already-seen holdout results remain exploratory. No paid resources or Phase 6 are authorized.

- `research/phase5/README.md`: actual direct worker-process runtime and bounded combined study. `implementation_gate.json` records the reviewed source and allowed initial resource/tuning runs. Preserve exact source provenance, the original Q artifact and shared study ledger. See `RESULTS.md` and `REVIEW.md` for final findings: C32 attained Q in 1/3 seeds and failed both held-out quality comparisons; C8 attained Q in 3/3 but failed quality versus D8 and the best-D byte requirement. C selected LR 0.001. All 18 selected tests completed once; both concurrent LM probes were resource-censored. The study used 34/40 LM attempts plus six residual attempts. Source remains frozen at `58304d7`. Phase 6 is not started. Application-protocol traffic excludes unmeasured Python process bootstrap; sampled allocator traces cannot establish the full joint-memory criterion. No paid resources are authorized.

- `research/phase4/README.md`: reviewed CPU baseline pipeline, with measured results in `research/phase4/RESULTS.md` and review in `research/phase4/REVIEW.md`. R/O/D choose LR 0.001; `quality_target.json` freezes Q=2.051837249174714 nats/target byte before combined training. Respect the persistent `ledger.json` attempt/time totals in Phase 5 (11 LM attempts used at Phase 4 completion; 34 after Phase 5). Calibration source revision is `fe97f9d`; exact-source checkpoint loading is required. At Phase 4 completion there was no combined model, test access, measured network traffic or paid resource use; consult Phase 5 for current results.
- `research/phase3/README.md`: runnable standard-library simulator and reproduction commands. See `research/phase3/REVIEW.md` for independent review. Synthetic endpoints, optimizer-state sentinels and modeled traffic do not establish training quality, native optimizer correctness or network performance.
- `research/PHASE2_DECISIONS.md`: user-confirmed Phase 2 choices, available hardware and budget constraints. Read before designing the protocol or experiments.
- `PROJECT_PHASES.md`: roadmap and progress.
- `research/phase1/README.md`: plain-language research framing.
- `research/phase1/OSP_EVIDENCE.md`: exact reference versions and evidence audit.
- `research/phase1/SOURCES.md`: literature and source-coverage limitations.
- `research/phase1/REVIEW.md`: historical review, with its later scope correction.

The user-confirmed central question above takes precedence over the earlier scheduler-focused proposal.

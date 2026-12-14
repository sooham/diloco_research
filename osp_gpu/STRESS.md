# Adversarial C4 study on four RTX 5090s

Can fixed overlapping subnetworks save at least 20% of the total modeled
communication needed to reach comparable full-model quality against the
cheapest tested DiLoCo interval? Run the whole four-rank job on one host,
one arm at a time. This package defines a prospective screen. It contains
no research results and gives no authorization to run it.

## Offline setup

From the repository root, use the existing Python 3.12 Blackwell environment.
Make uses /workspace/osp-env/bin/python if present. The default study directory
is .stress under the checkout. Set STRESS_ROOT to a separate persistent directory
before planning to change it. Keep the same absolute paths and source throughout.

```sh
make stress-preview
make stress-plan
make stress-check
make stress-test
make -n stress-a STRESS_EXECUTE=1
make stress-status
```

These commands need no GPU or dataset. Preview prints the exact costs and order.
Plan writes 12 A specifications, 20 B/C specifications, confirmation-slots.json
and matrix.json in .stress/plans. Check re-resolves them and tries all six possible
winner configurations per model in memory. Test uses synthetic evidence in
temporary directories. None of these starts the machine clock.

[The protocol JSON](configs/stress/protocol.json) and the [generator](stress/plan.py)
define the matrix. The generated files bind the sampler, dataset, masks, optimizer,
source hashes and timing limits. A changed freeze fails closed. Preserve existing
study directories including failed attempts. Direct low-level launches bypass the
study gates. Use the targets below for this experiment.

## Operator sequence

Only execute after technical review and run authorization. The first command
starts the **22 h 39 min** clock and can fetch missing bounded C4 shards.
Every line with STRESS_EXECUTE=1 can perform real GPU work. Run stages
separately and review their gates. No dependency silently runs a prior stage.

```sh
make stress-prepare
make stress-a STRESS_EXECUTE=1
make stress-b STRESS_EXECUTE=1
make stress-c STRESS_EXECUTE=1
make stress-select
make stress-d-150 STRESS_EXECUTE=1
make stress-d-400 STRESS_EXECUTE=1
make stress-holdout-select
make stress-holdout STRESS_EXECUTE=1
make stress-analyze
make stress-export
```

Use stress-b-calibrate or stress-c-calibrate with STRESS_EXECUTE=1 to pause after
the three references and Q freeze. The respective full stage rechecks and skips
the completed references. stress-d combines both confirmation commands. Review
gates/selections.json before D and gates/holdouts.json before holdout. Selection
reads artifacts and writes records. Only the separate holdout target scores data.

| Machine allocation | Maximum minutes | Limit |
|---|---:|---|
| Environment and bounded data | 45 | Existing environment required |
| A | 45 | 540 s fixture and eight probes up to 270 s each |
| B | 198 | 11 × 18 min |
| C | 315 | 9 × 35 min |
| D 150M | 216 | 12 × 18 min |
| D 400M | 420 | 12 × 35 min |
| Holdout including selection | 96 | Up to 24 once-only evaluations, 240 s each |
| Verify and export | 24 | Includes analysis |
| Total | 1,359 | No added contingency |

There is no spare time at all caps. The persisted deadline includes gaps between
commands. The controller limits each job by its own cap, remaining phase seconds
and remaining overall wall time. Downloading the entire corpus is outside this
workflow. The existing environment must already be available, for example from
the separate make venv recipe. Account for any additional setup or operator time
on the rental. Stop on any failed or unsettled attempt. Hardware failures,
timeouts and interrupted jobs remain incomplete. Preserve the logs and any
partial counters as lower bounds. The study lock serializes commands on this
root. Do not launch other jobs concurrently. There is no automatic retry,
rental management or provider shutdown. The operator handles billing and shutdown.

## Data and architecture

Preparation uses the pinned allenai/c4 revision and checked SentencePiece
artifact inherited from the comparison generator. Select English train shards
00000 and 00001, in order. The three separate 8 MiB validation prefixes are
00000 for monitoring, 00001 for reserved tuning and 00002 for holdout. A matching
C4_ROOT (default /workspace/osp-data/c4-full) supplies copies of already committed
shards via verified receipts. Never write into that directory. The regular
sharded preparer fetches missing files and validates the independent .stress/c4
cache. Wait for competing preparation activity to finish before timing jobs.
Require 281,600 train segments of 1,025 IDs, or 288,640,000 IDs for 288,358,400
target tokens, and at least 512 segments in each validation split. No cycling.
Every arm uses the same manifest. The training seed fixes initialization and
the order of blocks of 65,536 segments and their internal permutations.

The current [catalog](diloco.json) uses 12 blocks, RoPE, RMSNorm, bias-free
SwiGLU and tied vocabulary weights. The 150M variant has width 896 with
16 × 64 attention and 151,181,184 unique parameters. The 400M variant has
width 1,536 with 12 × 128 attention and 388,929,024 parameters. RoPE has no
learned position matrix. Use the generated estimates for these exact shapes.
The initial estimates in the request reflect different model choices.

All research arms use 16 sequences per GPU, context 1,024, 65,536 target
tokens per global step. This smaller batch changes optimization relative to
the 512-sequence preset. Microbatches are 16 for 150M and 8 for 400M. Use
BF16 Flash attention, FP32 weights, optimizer and synchronization, compiled
local features with fused CE and parallel full-model monitoring. R uses native
DDP with compile_ddp, fused_ce and ddp_monitor. D, C and O use compile_local
(which includes fused CE) and parallel_monitor. No automatic fallback.

AdamW uses peak 0.0004, betas 0.9 and 0.95, epsilon 1e-8, decay 0.1 on
matrices and zero on vectors, clip norm 1. D and C use outer Nesterov at
0.7 with momentum 0.9. Training compute per step uses the runtime integer
estimate. All arms have the same budget of 88,000 times the model's D100
step cost. Warmup spans 1,000 equivalent steps and cosine decay reaches
10% of peak at 88,000. Equal-token comparisons include different LR progress.

## Gates and primary endpoint

- **A** uses seed 17, isolated from research. Tiny 12-block C4 fixtures test
  known holder means, full-union reconstruction against separately assembled
  weights (absolute loss difference at most 0.002 nats/token), exact released
  state after process restart at step 4 versus continuation through step 8,
  and full-coverage D50 versus C50 (identical state hashes and losses). Both
  partial coverages run. Afterward time four rounds of D4, C4 at both coverages
  on both scales, plus 150M R and O at H1. Reconcile every observed tensor
  volume. Verify holder agreement at checkpoint writes. The throughput gate
  projects local updates, synchronization counts and monitoring from warm rounds,
  retaining observed startup. Inspect gates/projections.json. These short estimates
  cannot guarantee fit, especially for confirmation saves. Stop on invalid state,
  nonfinite loss, ownership/counter/restart disagreement, memory/storage failure or
  infeasible timing. Revise and revalidate the common path before any research
  stage if a configuration fails.
- **B and C** use seed 101. IDs 1–3 are D50, D100 and D200. IDs 4–6 repeat
  those intervals with combined 75%, IDs 7–9 with combined 50%. B10 is DDP,
  B11 synchronous SDP at 50%. Each rank owns 12, 9 or 6 blocks, each block
  has 4, 3 or 2 holders and each pair shares 12, 6 or 2 blocks respectively.
  Fixed balanced masks are identical across corresponding arms and seeds.
  D and controls cap at 2,400 updates, 75% at 3,200 and 50% at 4,200 or
  4,400 respectively. Screen to cap even after reaching Q. A complete negative
  150M screen still proceeds to 400M.
- **Calibration** freezes the median of the three reference losses at step
  1,600 plus 0.02 nats per target token separately for B and C, before any
  combined screen for that model. Use only assembled full-model monitor loss at
  step zero and every 200 steps, over 512 segments (524,288 targets), evaluation
  batch four. Attainment requires two consecutive observations at or below Q.
  Charge through the second. Never interpolate.
- **Selection** uses the first attainment of each combined arm. Minimize modeled
  total bytes through it, then training FLOPs, elapsed seconds and finally ID for
  an exact tie. Freeze both choices before any fresh seed. With no eligible arm,
  record a negative screen and skip that architecture's confirmation.
- **D** uses 202, 303 and 404, each with all three D references and the chosen
  arm. The recorded per-model, per-seed permutations use fixed shuffle seed
  61739. stress-select writes exact configs into confirmation/ with inherited
  caps and the actual frozen Q. Stop at the first confirmed hit or cap.
- **Holdout** uses the existing [final evaluation](FINAL_EVALUATION.md)
  for each completed confirmation endpoint once. A capped miss stays ineligible
  even with good holdout loss. Holdout never selects a model or checkpoint.

## Accounting and interpretation

For each FP32 tensor of size s with k holders, model training transfer as
2(k−1)s per synchronization, including the separate FP64 norm scalar reduction
for R/O. Add 3s per partial tensor on every full-group monitor broadcast, including
step zero, plus observed framed socket bytes. Report training, monitoring and
control separately. Use cumulative observations through Q and include terminal
checkpoint coordination and elapsed time for completed endpoints. Earlier
screen observations use counters to that actual observation. Holdout cost is
separate. NCCL operands, operation counts, peer staging and socket traffic are
different counters. Physical transfer stays unknown. Bootstrap, DDP startup
broadcasts, transport internals and teardown outside the counters limit claims.

Round diagnostics include local losses and gradient norms, clipping, final
update LR, compute and synchronization durations, pre-reduction waits,
TorchDynamo callback time, throughput and per-block changes. Compute the
norm-weighted mean pair cosine from individual and reduced delta norms.
This is the pair cosine for two holders. The variance is mean squared
distance from the mean. Partial models also score their own disjoint slices
of the same monitor set. Their extra forward FLOPs, timing and frame bytes
are charged separately from training FLOPs. The full-model loss is the sole
selection measure. Wait and Dynamo timers cover the indicated regions only.
DDP gradient reduction overlaps backward. Use warm rounds after the first for
steady speed. Sample GPU and host telemetry approximately once a second.

For each confirmation seed, divide combined modeled bytes to Q by the smallest
eligible D total for that seed. Missing references or incomplete endpoints
allow a narrower comparison only. Require all three ratios below 1 and median
at most 0.80, median paired FLOP and time ratios at most 1.10, and median token
ratio at most 1.80 against that same reference. Conservatively interpret
no material memory increase as no increase in maximum per-process peak CUDA
allocated bytes in any pair. Also inspect reserved and whole-device samples.
For each D interval, require mean paired holdout difference (combined minus D)
plus 1.8856 times sample SD divided by sqrt(3) at most 0.02 and every difference
at most 0.04. A wide interval can prevent a pass without proving inferiority.
Report D200 dominance explicitly. Three seeds on one host are a screen only.

Offline analysis reports actual points, budget differences and loss for
50/75/100% of the 2,400-step D100 FLOP budget (relative rounding tolerance
0.00001), D100 training-only and modeled-total bytes at 1,200/2,400 steps,
400-step token increments through 2,400, 50/75/100% of the shortest supported
elapsed endpoint, and 4/8/12 rounds. Compare the per-round FLOPs of combined
50% H100 and D50. The 400/800-step sensitivities subsample screening observations,
reapply the two-hit rule and subtract omitted broadcasts and known evaluation
frames. Remaining inspection/control costs are retained. These counterfactuals
do not change the primary result.

## Evidence and storage

- plans/ and gates/ hold source and config hashes, estimates, masks, data
  identity, hardware, gates and selection evidence. attempts/ records one
  reservation per job plus telemetry. runs/ contains raw ledgers, reports,
  logs, checkpoints and holdout records.
- Probes and screening keep one copy of each assembled weight across rank
  files, without resumable optimizer state. Confirmation and restart fixtures
  keep every private Adam state and store a single verified copy of identical
  released parameters and outer momentum. Restore recreates the separate
  references and checks the full state fingerprint. The existing default
  checkpoint layout is unchanged for other plans. Older checkpoints still
  require their original source. Estimated maximum tensor payload is about
  258 GiB. Allow extra space for metadata, compiler caches and ongoing C4
  growth. Check actual quota and keep at least 10 GiB in reserve.
- analysis.json contains comparisons and decisions. stress-export verifies
  checkpoint hashes in place and builds a local evidence.tar.gz of source,
  JSON, reports, logs and checksums. Large checkpoint and corpus payloads
  stay on disk. Preserve them separately before releasing the machine.
  Nothing is transferred externally.

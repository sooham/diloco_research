# Phase 5 exploratory follow-up: match DiLoCo training compute

Status: design approved in principle by the parent reviewer on 2026-11-03; implementation review and a new source/configuration freeze are required before training. This addendum does not change the completed Phase 5 study or turn its unsuccessful primary result into a success.

The question is whether the combined method can use its cheaper local steps to recover quality within the training compute used by full-model DiLoCo. Synchronization interval 8 means eight local optimizer steps between synchronizations; interval 32 means thirty-two.

## Audit of the existing estimate

The source of truth is `osp_training/phase5.py::flops` at reviewed revision `58304d7`. All four workers are counted. Each local step uses two sequences of 128 target bytes per worker: 1,024 targets in total. The byte language model has width 128, four attention heads, feed-forward width 512, vocabulary 256 and six blocks. Full DiLoCo executes six blocks per worker; half-overlap combined workers execute four. The tied embedding/output weight is one parameter allocation, but the output projection is executed by every worker.

With batch `b=2`, sequence length `t=128`, width `d=128`, feed-forward width `f=512`, the estimated matrix forward cost per worker is

`blocks × (8btd² + 4btdf + 4bt²d) + 2btd×256`.

Multiply-add counts as two FLOPs. The three block terms are attention projections, feed-forward projections and attention score/value products. The estimate uses dense square attention despite causal masking. Backward is estimated as twice matrix forward, AdamW as 16 operations per resident parameter, and local/outer synchronization as `Σ P_j(8c_j+1)/H`, where `c_j` is the number of holders. The latter is an explicit heuristic, not a literal native instruction count: the visible delta/reduction/outer-update arithmetic is approximately `8c_j` operations per scalar; the extra one was already present in the frozen convention.

| Component, all four workers | Full DiLoCo | Combined, coverage 0.5 |
|---|---:|---:|
| Unique full-model parameters | 1,239,040 | 1,239,040 |
| Resident parameters per worker | 1,239,040 | 842,496 |
| Matrix forward per training step | 2,885,681,152 | 1,946,157,056 |
| Estimated backward per step | 5,771,362,304 | 3,892,314,112 |
| Estimated AdamW per step | 79,298,560 | 53,919,744 |
| Estimated outer/reduction per round | 40,888,320 | 28,198,912 |

| Arm | Estimated training FLOPs per step | Training FLOPs at 2,048 steps |
|---|---:|---:|
| D8 | 8,741,453,056 | 17,902,495,858,688 |
| D32 | 8,737,619,776 | 17,894,645,301,248 |
| C8 | 5,895,915,776 | 12,074,835,509,248 |
| C32 | 5,893,272,128 | 12,069,421,318,144 |

Normalization, GELU, softmax, cross-entropy, indexing, clipping, finite checks, hashing, copies and serialization are omitted. Adam bias-correction/scalar work and exact optimizer kernels are approximated. These are structural estimated FLOPs, not measured hardware FLOPs or elapsed time. Phase 4's native profiler check verified linear forward operations; it did not validate all attention or backward operations. Keep this same declared convention for comparability and report wall time separately.

One full-model monitor evaluation covers 131,072 target bytes and costs an estimated 369,367,187,456 forward FLOPs. Seventeen evaluations, including initialization, cost 6,279,242,186,752. Thus original training plus monitoring costs 24,181,738,045,440 for D8 and 24,173,887,488,000 for D32. The already completed official-test evaluation has 1,281,920 targets and costs another 3,612,512,092,160 per endpoint; training, monitoring and test are reported separately.

The previous secondary compute comparison shortened baselines to the last available checkpoint below C32's 2,048-step budget. Its coarse 128-step checkpoint grid also left unused budget. It did not train C for longer under full DiLoCo's budget. Preserve that analysis as originally frozen.

## Exact new allocation and rounding

Use the common strict training budget **B = 17,894,645,301,248**, the lower D32 endpoint cost. Reuse the original complete D8 and D32 endpoints for seeds 1, 2 and 3; do not rerun or retune them. D8's retained endpoint uses 0.04387099% more training compute than B, explicitly disclosed in every comparison.

For combined arm with step cost `F` and synchronization interval `H`, run `N = H × floor(B/(H×F))` steps from scratch. A full extra round would exceed B for both arms.

| New arm | Steps | Rounds | Training FLOPs | Unused B | B used | Target exposures | Unique segments |
|---|---:|---:|---:|---:|---:|---:|---:|
| C8 | 3,032 | 379 | 17,876,416,632,832 | 18,228,668,416 | 99.89813339% | 3,104,768 | 24,256 |
| C32 | 3,008 | 94 | 17,726,962,561,024 | 167,682,740,224 | 99.06294460% | 3,080,192 | 24,064 |

The next full round, at step 3,040, would exceed B by 28,938,657,792 for C8 and 20,901,967,872 for C32. C8 uses 48.046875% more target exposures than its original 2,048-step run; C32 uses 46.875% more. Both remain within the first deterministic training epoch. Keep the original paired seeds, model initialization and stream order; the original data prefix is followed by additional training data.

Allocate the remaining six LM attempts once each to `(seed,arm)` in fixed order `(1,C8), (1,C32), (2,C32), (2,C8), (3,C8), (3,C32)`. No pilot, tuning, overlap diagnosis or retry allocation is added. Failures and partial rounds remain charged. If an attempt fails, retain it and report incomplete evidence; do not replace it outside the six allocations.

This is an explicit amendment of the old 2,048-step per-run cap only for these six settings. The shared ledger remains authoritative: 34 of 40 LM attempts were already used, with six of eight residual attempts used. The 40-attempt and 24-active-hour study caps, two-hour run cap, 10 GiB aggregate project ceiling, OS-pressure and sustained-swapping stops remain. Preparation and review count as active time. No paid resources or new concurrent resource probes are included.

## Learning rate and monitoring

Keep peak LR 0.001, AdamW/outer optimizer settings, masks, clipping and preserved local moments unchanged. Do not resume old C checkpoints: their learning-rate decay was tied to 2,048 steps, and they cannot represent this new schedule.

For zero-based next update `s`, define `p = min(1, (s+1)F/B)` and warmup fraction `w=1/16`. Use LR `0.001 p/w` during warmup; afterwards use `0.001 × [0.1 + 0.9(1+cos(π(p-w)/(1-w)))/2]`. The original D schedule is exactly reproduced when B is that D arm's own 2,048-step cost. The common-budget C schedule is continuous through step 2,048 and never rises again. Rounding leaves final LR approximately 0.000100002621820714 for C8 and 0.000100221837295042 for C32, both slightly above the floor because training stops below B.

Perform exactly seventeen monitor evaluations at released rounds `H × floor((kB/16)/(HF))` for `k=0…16`. This matches the baselines' monitor count and approximate compute fractions, with floor lag less than one synchronization round. Store both desired and realized compute fractions. Explicit grids:

- C8: `0,184,376,568,752,944,1136,1320,1512,1704,1896,2080,2272,2464,2648,2840,3032`.
- C32: `0,160,352,544,736,928,1120,1312,1504,1696,1888,2080,2272,2464,2656,2816,3008`.

Both use the unchanged full six-block evaluator and the same 131,072-target monitor prefix. Monitoring cost is identical to retained D. New training-plus-monitor totals are 24,155,658,819,584 for C8 and 24,006,204,747,776 for C32. Retain exact application-protocol accounting and both common snapshot accounting and the favorable full-baseline accounting. Initialization, inspection, checkpoint control and STOP traffic remain counted. Multiprocessing bootstrap bytes and physical WAN traffic remain unmeasured.

Q remains 2.051837249174714 nats/target byte, bound to the original artifact SHA-256 `436359ace8ad423c79e7c0647aa58c3a30ed5ce1be1e804f5eefc3c45c8b43cd`. Target attainment means **two consecutive evaluations on the declared grid** both at or below Q, charged at the second evaluation's counters/time. The old requirement for an exact 128-step gap must not be reused on the new grid. No interpolated crossing, extra validation evaluations or outcome-dependent stopping. This changes observation spacing in step units while keeping compute fractions comparable; disclose that limitation.

## Interpretation and holdout policy

This is an **exploratory matched-compute addendum**. The original official-test losses and seeds are already observed. A new freeze prevents further within-addendum tuning but cannot make that holdout fresh. The original D endpoints and their recorded test results are retained without re-evaluation. Six new C final checkpoints are preselected by the fixed step rule, subject to completion; official-test access remains closed until the parent reviews and records their identities. Any subsequently authorized evaluation is once per selected new checkpoint, explicitly on an already-seen holdout. No checkpoint selection by test score and no post-test retuning.

Keep C32 versus both D8 and D32 as the primary comparison and C8 secondary. Report paired per-seed endpoint differences, mean/spread and the original 0.02 noninferiority margin/0.04 individual guard as descriptive exploratory screens. Also report all available communication-to-Q pairs, censoring, data, estimated compute, elapsed time and sampled resources. The old D nonattaining seeds remain censored; improved C endpoints cannot manufacture a complete all-seed best-D communication comparison. A fresh confirmatory claim would require an independent untouched evaluation design and a separately authorized study, not relabeling this six-attempt follow-up.

## Implementation and review gates

Use a small explicit, versioned schedule/configuration extension in the existing runtime and a separate addendum runner/allocation/analysis module. Reuse model, transport, resource guards and accounting. Preserve exact old default arithmetic, immutable revision `58304d7`, original per-attempt source snapshots and all original reports. Do not weaken exact-source checkpoint loading. Historical checkpoints/evidence are reproduced using their historical source, not by pretending the new runtime is identical.

Before training, tests must cover exact D schedule equivalence, monotone post-warmup C rates/no 2,048 restart, full-round budget flooring, all seventeen evaluation boundaries, numerical native-versus-IPC parity, checkpoint/config/source validation, budget allocation and failure accounting. Freeze the reviewed new source, budget/convention, schedule, order, grids, data/Q hashes and analysis rules. Review the resulting immutable gate before launching any of the six attempts. Keep original conclusions and addendum results in separate records.

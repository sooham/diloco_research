# Phase 4 measured baseline evidence

These are local sequential CPU results, not a result for the OSP + DiLoCo combination. Attempt reports and exact source/data/runtime hashes are retained in [results](results). The global [ledger](ledger.json) includes preparation and every attempt; binary checkpoints and per-step logs are local ignored artifacts.

## Residual correctness stage

All standard baselines began at full-model validation loss 0.688261 and ran 128 logical steps. Four workers consumed 8,192 example exposures in each run.

| Baseline | Final validation loss | Accuracy | Attempt seconds |
|---|---:|---:|---:|
| R, resumed at step 64 | 0.125365 | 96.68% | 3.55 |
| O, fixed half-interior masks | 0.214247 | 94.34% | 2.39 |
| D8 | 0.141394 | 96.78% | 3.22 |
| D32 | 0.113176 | 97.56% | 2.91 |

R's complete model/optimizer/reference state after actual process resumption matched the uninterrupted preliminary run exactly. The fixed-batch R check reduced full-model loss on its 64 training examples from 0.683437 to 0.016852 and reached 100% accuracy. The six residual attempts used under 18 seconds of measured attempt time. These outcomes are sanity checks on the chosen synthetic task.

## Resource pilots

Each LM pilot used seed 0, four logical workers, two segments per worker, 32 local steps and one full monitor-prefix evaluation at initialization. All completed with normal OS pressure and no sustained swapout trigger.

| Arm | Full unique parameters | Parameters per worker | Elapsed seconds | Peak process RSS, MiB |
|---|---:|---:|---:|---:|
| R | 1,239,040 | 1,239,040 | 9.29 | 424.9 |
| O | 1,239,040 | 842,496 | 7.09 | 383.0 |
| D8 | 1,239,040 | 1,239,040 | 8.78 | 462.5 |

The native profiler counted 620,756,992 major linear forward FLOPs for a full worker batch and 419,430,400 for an O worker batch, exactly matching the structural projection/FFN/head counts. Causal attention score/value products remain separately estimated because the fused operator is not counted in those profiler matrix entries. This validates major ledger terms, not every operation or backward estimate.

The RSS figures include all four sequential workers, the separate evaluator object and observed runtime/scratch. They are not four concurrent-process peaks, per-worker peaks, or a joint memory result. The nominal two-GiB preallocation forecast and measured peaks were comfortably below the 10 GiB project ceiling.

## Learning-rate and target calibration

All six prescribed 256-step tuning trials completed. Selection uses the mean of tune loss at steps 128 and 256, not the best checkpoint. All six shared exact source, runtime and dataset identifiers; see [selection.json](selection.json).

| Family | Mean tune loss at LR 0.0003 | Mean tune loss at LR 0.001 | Selected rate |
|---|---:|---:|---:|
| R | 2.786609 | 2.576268 | 0.001 |
| O | 2.802381 | 2.577692 | 0.001 |
| D, tuned at H=8 | 2.688127 | 2.632353 | 0.001 |

D32 inherits the D8 rate. Both seed-0 target runs completed all 2,048 steps under calibration code revision `fe97f9d844109d251d6b0d28ec4b4d6710fe0670`, with normal OS pressure and no sustained swapout trigger. Monitor loss at initialization was 5.482811 nats per byte.

| Arm | Monitor loss at 1,920 | Monitor loss at 2,048 | Last-two mean | Elapsed seconds | Peak process RSS, MiB |
|---|---:|---:|---:|---:|---:|
| D8 | 2.041978 | 2.021697 | 2.031837 | 390.14 | 436.0 |
| D32 | 2.069670 | 2.051216 | 2.060443 | 345.59 | 468.6 |

Both improve by more than the required 0.1 nats per byte. The frozen [quality target](quality_target.json) is `min(2.031837249174714, 2.0604431200772524) + 0.02 = 2.051837249174714` nats per byte. D32's two-evaluation mean is above Q; its single last checkpoint being below Q is not a two-evaluation target hit. The target is frozen before any combined-method training.

Each target run consumed 2,097,152 training target-byte exposures from 16,384 distinct 129-byte segments, plus 17 monitor-prefix evaluations of 131,072 targets each. D8 used 332.00 seconds in training, 40.85 in evaluation and 8.69 in checkpoint writes; D32 used 291.67, 37.94 and 7.63 seconds respectively. Total attempt time also includes initialization, checks and reporting overhead. Estimated training work was 17.9025 trillion FLOPs for D8 and 17.8946 trillion for D32, plus 6.2792 trillion estimated evaluation FLOPs each. These structural estimates have the operator limitations described in the README and raw reports. Each run wrote about 1.595 GB of checkpoint data cumulatively while retaining only its last complete checkpoint.

## Budget and handoff

The six residual attempts used 17.856 seconds of measured attempt time, leaving two of eight attempts. The 11 LM attempts used 1,034.823 seconds of measured attempt time: three resource pilots, six tuning trials and two target runs. Twenty-nine of the shared 40 Phase 4–5 LM attempts remain. Active preparation/review time is additionally charged in the [ledger](ledger.json); its final closed-session total, rather than attempt time alone, determines the remaining 24-hour allowance.

No combined model has been trained and no official test metrics have been accessed. Phase 5 still needs the combined implementation, common measured transport/accounting, three-seed confirmation and the communication-to-Q decision. This phase supplies working baselines and a frozen target, not evidence that combining smaller updates with infrequent synchronization preserves quality.

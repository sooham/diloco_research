# What does reaching the same target mean?

The selected 50% masks crossed the full-model validation threshold with fewer modeled training bytes. **At those crossings, DiLoCo had already learned more.** The difference was visible in the monitor losses before the once-only holdout evaluations.

![Modeled training savings at two definitions of quality in B and C, and per-seed monitor and holdout gaps in D](isovalidation.png)

## Two ways to read the screens

The top panels show [B](../stress_b_150m/) and [C](../stress_c_400m/) on seed 101. Each mask is compared to full DiLoCo H200, the cheapest qualifying reference.

- **Green** follows the planned rule. Record training through the second of two consecutive evaluations at or below Q for each run.
- **Purple** asks how many training bytes the combined arm spent by its first observed loss at least as good as DiLoCo's second qualifying loss. This additional diagnostic uses one actual observation. It does not establish sustained attainment or change selection.

At 150M, demanding a closer match cut the selected 50% arm's saving from 35.6% to 17.2%. At 400M, 20.7% remained, but training tokens increased by 90% against the 80% allowance. Training operand volume rose by about 7% at both sizes for the closer match. Neither cleared all practical requirements under this diagnostic. Actual crossings between evaluations are unknown.

The 75% H200 arm crossed with a smaller quality gap in both models. Read [the C6 supervision record](../stress_c_400m/runs/C6/) alongside the 400M result. Excluding that arm leaves the 50% selection unchanged.

## Where the difference appeared

The lower panels compare the selected 50% H200 and full H200 arms in [D](../stress_d/). Each point subtracts the reference loss on the same seed at the corresponding observation. Absolute update counts differ. The holdout uses exactly the checkpoint from the second observation.

| Size | First qualifying monitor | Second qualifying monitor | Held-out at second checkpoint |
|---|---:|---:|---:|
| 150M | +0.0543 | +0.0976 | +0.0968 |
| 400M | +0.0088 | +0.0428 | +0.0448 |

Differences are three-seed means in nats per target token. Full DiLoCo improved more between the two observations on average. The second monitor gaps closely track the held-out gaps. These data show a mismatch in endpoint quality. They leave open whether the methods generalize differently at identical monitor loss. The formal comparison against all three intervals uses the [paired bounds and individual differences](../stress_d/README.md#once-only-holdout-check).

## Reproduce the figure

Run `python osp_gpu/reports/stress_study/plot.py` with Matplotlib. It reads the public [B costs](../stress_b_150m/to_q.csv), [B matches](../stress_b_150m/reference_loss.csv), [C costs](../stress_c_400m/to_q.csv), [C matches](../stress_c_400m/reference_loss.csv), [D endpoints](../stress_d/endpoints.csv), [D ratios](../stress_d/ratios.csv) and [D holdout scores](../stress_d/holdout.csv) alongside the frozen B and C thresholds. It requires no checkpoints, raw corpus, GPUs or new evaluations.

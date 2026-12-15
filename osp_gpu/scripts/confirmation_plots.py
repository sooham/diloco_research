"""Headless plots of verified Stage D rows. All costs are for training alone."""
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .stress_plots import INK, FAINT, RULE, JADE, RUST, BLUE, PURPLE, finish


def page(title, subtitle, height, labels, columns):
    fig, axes = plt.subplots(1, columns, figsize=(14, height), squeeze=False)
    fig.subplots_adjust(left=.225, right=.95, top=1 - 1.96 / height, bottom=1.52 / height, wspace=.22)
    fig.text(.045, 1 - .37 / height, "PHASE D     /     ENGLISH C4     /     INDEPENDENT SEEDS",
             weight="bold", fontsize=11, color=JADE)
    fig.text(.045, 1 - .85 / height, title, weight="bold", fontsize=22)
    fig.text(.045, 1 - 1.21 / height, subtitle, color=FAINT, fontsize=11.5)
    for ax in axes[0]:
        ax.set_ylim(len(labels) - .5, -.5)
        ax.set_yticks(range(len(labels)), labels if ax == axes[0, 0] else [])
        ax.tick_params(length=0, pad=11)
        ax.grid(axis="x", color=RULE, lw=.7)
    return fig, axes[0]


def qualification(path, data):
    rows = data["tables"]["endpoints"]
    labels = [f"{r['scale']}   ·   {r['seed']}     " +
              (f"D{r['H']}" if r["coverage"] == 1 else f"{r['coverage']:.0%} H{r['H']}") for r in rows]
    fig, (quality, transfer) = page("Which endpoints qualified?",
        "Full-model loss relative to each size’s target. The training cost at a cap is shown for context.",
        3.5 + .4 * len(rows), labels, 2)
    quality.set_title("Monitor loss minus Q   ·   nats/token", loc="left", pad=16)
    transfer.set_title("Modeled training transfer   ·   GB", loc="left", pad=16)
    quality.axvline(0, color=INK, lw=1)
    max_gb = max((r["training"] / 1e9 for r in rows if r["training"]), default=1)
    transfer.set_xlim(0, max_gb * 1.24)
    for i, r in enumerate(rows):
        if i % 4 == 0 and i:
            for ax in (quality, transfer):
                ax.axhline(i - .5, color=RULE)
        if r["status"] == "missing":
            transfer.text(0, i, "Unavailable", color=FAINT, va="center")
            continue
        attained = r["status"] == "attained"
        color = (BLUE if r["coverage"] == 1 else JADE) if attained else RUST
        gap, gb = r["loss"] - r["q"], r["training"] / 1e9
        quality.plot(gap, i, "o" if attained else "X", ms=8, color=color)
        quality.annotate(f"{gap:+.4f}", (gap, i), xytext=(10, 0), textcoords="offset points",
                         fontsize=10.5, va="center", color=color)
        transfer.barh(i, gb, color=color, height=.42)
        transfer.text(gb + .025 * max_gb, i, f"{gb:.2f}", va="center", color=color, fontsize=10.5)
    a, b = quality.get_xlim()
    quality.set_xlim(a, b + .19 * (b-a))
    finish(fig, path,
           "Blue circles mark DiLoCo and green circles mark combined training. Rust crosses mark misses at the step cap.\n"
           "Qualification requires two observations at or below Q, 200 updates apart. Each row shows the last observed point.")


def ratios(path, data):
    rows = data["tables"]["ratios"]
    labels = [f"{r['scale']}       seed {r['seed']}" for r in rows]
    fig, axes = page("Training cost relative to the cheapest DiLoCo arm",
        "Each seed uses one reference for all four ratios. Values below one favor combined training.",
        4.25 + len(rows) * .74, labels, 2)
    groups = [("training", "operands_training", "Modeled transfer", "NCCL operands"),
              ("flops", "tokens", "Training FLOPs", "Training tokens")]
    for ax, (a, b, title_a, title_b) in zip(axes, groups):
        limit = max(1, max((r[k] or 0 for r in rows for k in (a, b)), default=1))
        ax.set_xlim(0, limit * 1.24)
        ax.axvline(1, color=INK, lw=1.2)
        if a == "training":
            ax.axvline(.8, color=RUST, lw=1.3, ls="--")
        ax.set_xlabel("Combined / DiLoCo", labelpad=9)
        for f, offset, color in ((a, -.17, JADE), (b, .17, BLUE)):
            for i, r in enumerate(rows):
                if i and r["scale"] != rows[i-1]["scale"] and f == a:
                    ax.axhline(i - .5, color=RULE)
                if r[f] is None:
                    if f == a:
                        ax.text(.03, i, "No qualifying pair", color=FAINT, va="center")
                    continue
                value = r[f]
                ax.barh(i + offset, value, height=.22, color=color)
                suffix = "*" if r["qualified_references"] < 3 else ""
                ax.text(value + limit * .022, i + offset, f"{value:.3f}×{suffix}", color=color,
                        fontsize=10, va="center", bbox=dict(facecolor="white", edgecolor="none", pad=.6))
        handles = [Patch(color=JADE, label=title_a), Patch(color=BLUE, label=title_b)]
        ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(-.04, 1.01), frameon=False, fontsize=10.5,
                  ncol=2, columnspacing=1.1, handlelength=1.25)
    finish(fig, path,
           "The dashed line marks the 0.80 median transfer limit. Each individual transfer ratio must also be below 1.\n"
           "An asterisk marks a comparison with fewer than three qualifying references. Physical link traffic is unknown.")


def holdout(path, data):
    rows = data["tables"]["paired"]
    labels = [f"{r['scale']}    vs    D{r['H']}" for r in rows]
    fig, (ax,) = page("Does held-out quality stay within tolerance?",
        "Each point shows combined loss minus DiLoCo loss in nats/token. Negative values favor combined training.",
        4.38 + len(rows) * .86, labels, 1)
    seeds = data["protocol"]["confirmation_seeds"]
    rules = data["protocol"]["analysis"]
    ax.axvline(0, color=INK, lw=1.2)
    ax.axvline(rules["max_upper_loss"], color=RUST, ls="--", lw=1.3)
    ax.axvline(rules["max_paired_loss"], color=PURPLE, ls=":", lw=1.8)
    offsets = (-.29, -.1, .09)
    for i, r in enumerate(rows):
        if i and r["scale"] != rows[i-1]["scale"]:
            ax.axhline(i - .5, color=RULE)
        if r["upper"] is not None:
            ax.plot([r["mean"], r["upper"]], [i+.29]*2, lw=2.2, color=INK)
            ax.plot(r["mean"], i+.29, "D", color=INK, ms=6)
            ax.plot(r["upper"], i+.29, "|", color=INK, ms=12, mew=2)
        else:
            ax.text(.015, i+.29, f"{r['n']}/3 pairs available, bound withheld",
                    transform=ax.get_yaxis_transform(), color=FAINT, fontsize=9.5, va="center")
    for seed, dy, color, marker in zip(seeds, offsets, (BLUE, JADE, RUST), ("o", "s", "^")):
        ax.scatter([r[f"seed_{seed}"] for r in rows], [i+dy for i in range(len(rows))],
                   label=f"Seed {seed}", color=color, marker=marker, s=58, zorder=4)
    handles, _ = ax.get_legend_handles_labels()
    handles.append(Line2D([0], [0], color=INK, marker="D", label="Mean to one-sided 90% upper bound"))
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(-.02, 1.01), ncol=4, frameon=False,
              fontsize=10.5, columnspacing=1.4)
    ax.margins(x=.08)
    ax.set_xlabel("Paired difference in holdout loss", labelpad=9)
    finish(fig, path,
           "The dashed line marks +0.02 for each upper bound. The dotted line marks +0.04 for each seed.\n"
           "Only qualifying pairs appear. Three seeds give limited precision. A wide bound alone cannot establish degradation.")


def render(base, data):
    if not data["tables"]["endpoints"]:
        return
    out = base / "plots"
    out.mkdir(exist_ok=True)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
                         "axes.labelcolor": FAINT, "xtick.color": FAINT, "ytick.color": FAINT,
                         "axes.spines.top": False, "axes.spines.left": False,
                         "axes.spines.right": False, "axes.spines.bottom": False,
                         "axes.axisbelow": True, "figure.facecolor": "white"}):
        qualification(out / "qualification.png", data)
        ratios(out / "ratios.png", data)
        if data["stage"] == "D-holdout":
            holdout(out / "holdout.png", data)

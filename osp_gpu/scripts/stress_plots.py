"""Render the three training-budget views for a verified B or C screen."""
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle

INK, FAINT, RULE = "#182e43", "#506578", "#dce5ea"
BLUE, JADE, RUST, PURPLE = "#205b9e", "#007e70", "#bc4b27", "#78528d"
COLORS = [BLUE] * 3 + [JADE] * 3 + [RUST] * 3 + [PURPLE] * 2


def frame(stage, number, title, subtitle, height=9.4):
    fig = plt.figure(figsize=(14, height))
    scale = {"B": "150M", "C": "400M"}[stage]
    fig.text(.044, .95, f"{number:02d}   /   PHASE {stage}      •      {scale}      /      ENGLISH C4      /      SEED 101",
             color=JADE, weight="bold", fontsize=11)
    fig.text(.044, .889, title, weight="bold", fontsize=23)
    fig.text(.044, .847, subtitle, color=FAINT, fontsize=12)
    return fig


def finish(fig, path, footnote):
    fig.text(.044, .032, footnote, color=FAINT, fontsize=10.5, linespacing=1.5)
    fig.savefig(path, metadata={"Software": "Matplotlib"}, dpi=155)
    plt.close(fig)


def labels(ax, arms):
    ax.set_yticks(range(len(arms)), [f"{slot}   {method}" for slot, method in arms.items()])
    for color, label in zip(COLORS, ax.get_yticklabels()):
        label.set_color(color)
        label.set_fontweight("bold")
    ax.set_ylim(len(arms) - .5, -.5)
    ax.tick_params(axis="both", length=0, pad=10)
    for j in range(3, len(arms), 3):
        ax.axhline(j - .5, color=RULE, linewidth=1)


def flops(path, stage, arms, points):
    fig = frame(stage, 1, "Full-model loss at fixed training compute",
                "Markers show observed loss. The table gives the last scheduled step within each training budget.")
    ax = fig.add_axes([.23, .16, .435, .56])
    labels(ax, arms)
    ax.grid(axis="x", color=RULE, linewidth=.8)
    ax.set_xlabel("Monitor loss in nats/token    ·    lower is better", labelpad=11)
    columns = [.752, .84, .928]
    for x, title in zip(columns, ["50%", "75%", "100%"]):
        fig.text(x, .737, title, ha="right", weight="bold", color=FAINT)
    for i, slot in enumerate(arms):
        ax.plot([p[slot]["loss"] for p in points], [i] * 3, color="#b4c6d2", lw=2.3)
        for j, x in enumerate(columns):
            row = points[j][slot]
            fig.text(x, .16 + .56 * (1 - (i + .5) / len(arms)), f"{row['step']:,}",
                     ha="right", va="center", weight="bold" if j == 2 else "normal")
    for j, (pct, c, marker) in enumerate(zip((50, 75, 100), (RUST, BLUE, JADE), ("^", "s", "o"))):
        budget = points[j][stage + "2"]["budget"]
        ax.scatter([points[j][k]["loss"] for k in arms], range(len(arms)), marker=marker,
                   s=150 if j == 1 else 90, color=c, edgecolors="white", zorder=3, linewidth=1,
                   label=f"{pct}%    {budget / 1e15:.2f} PFLOPs")
    fig.legend(loc="upper left", bbox_to_anchor=(.036, .816), ncol=3, frameon=False, columnspacing=2.8)
    finish(fig, path,
           "The full budget is DiLoCo H100 at 2,400 steps. The relative rounding tolerance for estimated training FLOPs is 0.001%.\n"
           "Validation compute is excluded. Overlapping markers indicate the same observed loss. Exact budget differences are in budgets.csv.")


def communication(path, stage, arms, points):
    fig = frame(stage, 2, "Full-model loss at fixed training communication",
                "Budgets use DiLoCo H100 at 1,200 and 2,400 steps. Bars show the share of each training budget used.",
                height=10.3)
    ax = fig.add_axes([.232, .145, .715, .593])
    labels(ax, arms)
    ax.set_xlim(0, 2)
    ax.set_xticks([])
    for j, column in enumerate(points):
        x = .232 + .715 * ((j + .5) / 2)
        limit = column[stage + "2"]["budget"]
        fig.text(x, .783, f"{limit / 1e9:.3f} GB", ha="center", weight="bold", fontsize=14)
        for dx, title in [(-.374, "Loss ↓"), (-.139, "Step"), (.196, "Training bytes used")]:
            fig.text(x + dx * .715 / 2, .749, title, ha="center", fontsize=10, color=FAINT)
        best = min(p["loss"] for p in column.values())
        for i, slot in enumerate(arms):
            p = column[slot]
            fraction = p["fraction_used"]
            if p["loss"] == best:
                ax.add_patch(Rectangle((j + .018, i - .452), .964, .904, color="#d5f2e8", lw=0))
            color = INK if p["step"] else FAINT
            ax.text(j + .126, i, f"{p['loss']:.4f}", ha="center", va="center", weight="bold",
                    color=color, fontsize=12)
            ax.text(j + .361, i, f"{p['step']:,}" + ("*" if p["at_cap"] else ""),
                    ha="center", va="center", fontsize=11, color=color)
            ax.barh(i, .296, left=j + .47, color="#e7edf0", height=.28)
            ax.barh(i, .296 * fraction, left=j + .47, color=COLORS[i], height=.28)
            ax.text(j + .932, i, f"{fraction:.1%}", ha="right", va="center", fontsize=10.5, color=color)
    ax.axvline(1, color=RULE, lw=1)
    fig.text(.044, .095, "Green shading marks the lowest loss in each column.     *  The run reached its step cap.",
             fontsize=11, color=JADE, weight="bold")
    finish(fig, path,
           "Loss is in nats/token. Step zero means the first trained observation exceeds the budget. Only actual observations appear.\n"
           "Decimal GB count modeled tensor transfers for training. Reconstruction, validation and control traffic are excluded.")


def tokens(path, stage, arms, points):
    fig = frame(stage, 3, "Full-model loss at equal training token counts",
                "Paired runs use the same data order. All panels share a loss scale. Lower is better.",
                height=10.6 if stage == "B" else 7.0)
    xs = [col[stage + "2"]["budget"] / 1e6 for col in points]
    rows, columns = (2, 2) if stage == "B" else (1, 3)
    axes = fig.subplots(rows, columns, sharex=True, sharey=True)
    fig.subplots_adjust(left=.093, right=.969, top=.753, bottom=.15 if stage == "B" else .2,
                        wspace=.12, hspace=.32)
    limits = [p["loss"] for col in points for p in col.values()]
    for j, ax in enumerate(axes.flat):
        group = [j, j + 3, j + 6] if j < 3 else [9, 10]
        title = ["H = 50", "H = 100", "H = 200", "Synchronous controls   ·   H = 1"][j]
        ax.set_title(title, loc="left", weight="bold", fontsize=13, pad=11)
        for m, i in enumerate(group):
            slot = list(arms)[i]
            name = ["DiLoCo", "Combined 75%", "Combined 50%"][m] if j < 3 else arms[slot]
            ax.plot(xs, [p[slot]["loss"] for p in points], marker=["o", "s", "^"][m],
                    color=COLORS[i] if j < 3 else [BLUE, PURPLE][m], linewidth=2.2, markersize=6.2,
                    markeredgecolor="white", markeredgewidth=.65, label=name)
        ax.set_ylim(min(limits) - .12, max(limits) + .12)
        ax.set_xticks(xs, [f"{x:.1f}" for x in xs])
        ax.tick_params(length=0, pad=8, labelsize=10)
        ax.grid(axis="y", color=RULE)
        ax.legend(loc="upper right", fontsize=10.1, frameon=False)
    fig.text(.024, .46, "Monitor loss   /   nats per token", rotation=90, va="center", color=FAINT)
    fig.text(.53, .081 if stage == "B" else .102, "Training targets in millions", ha="center", color=FAINT)
    finish(fig, path,
           "Training steps 400 through 2,400 in increments of 400. Learning rates follow cumulative compute, so they can differ at equal token counts.")


def render(base, stage, data):
    """Plots only consume verified rows from the three training budget views."""
    out = base / "plots"
    out.mkdir(exist_ok=True)
    arms = {r["slot"]: r["method"] for r in data["endpoints"]}
    budgets = {}
    for p in data["budgets"]:
        budgets.setdefault(p["metric"], {}).setdefault(p["index"], {})[p["slot"]] = p
    settings = {"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
                "axes.labelcolor": FAINT, "xtick.color": FAINT, "ytick.color": FAINT,
                "axes.spines.top": False, "axes.spines.left": False,
                "axes.spines.right": False, "axes.spines.bottom": False,
                "axes.axisbelow": True, "figure.facecolor": "white"}
    with plt.rc_context(settings):
        for field, draw in [("flops", flops), ("training", communication), ("tokens", tokens)]:
            draw(out / f"iso{draw.__name__}.png", stage, arms, list(budgets[field].values()))

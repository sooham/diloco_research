"""Draw the four Phase B figures from the verified tables using Matplotlib."""
import csv

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

from analyze import BASE, SLOTS, REFS, read

INK, FAINT, RULE = "#182e43", "#506578", "#dce5ea"
BLUE, JADE, RUST, PURPLE = "#205b9e", "#007e70", "#bc4b27", "#78528d"
COLORS = [BLUE] * 3 + [JADE] * 3 + [RUST] * 3 + [PURPLE] * 2
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
                     "axes.labelcolor": FAINT, "xtick.color": FAINT, "ytick.color": FAINT,
                     "axes.spines.top": False, "axes.spines.left": False,
                     "axes.spines.right": False, "axes.spines.bottom": False,
                     "axes.axisbelow": True, "figure.facecolor": "white", "savefig.dpi": 155})


def rows(file):
    with (BASE / file).open() as handle:
        return list(csv.DictReader(handle))


def frame(number, title, sub, height=9.4):
    fig = plt.figure(figsize=(14, height))
    fig.text(.044, .95, f"{number:02d}   /   PHASE B      •      150M      /      ENGLISH C4      /      SEED 101",
             color=JADE, weight="bold", fontsize=11)
    fig.text(.044, .889, title, weight="bold", fontsize=23)
    fig.text(.044, .847, sub, color=FAINT, fontsize=12)
    return fig


def finish(fig, name, footnote):
    fig.text(.044, .032, footnote, color=FAINT, fontsize=10.5, linespacing=1.5)
    directory = BASE / "plots"
    directory.mkdir(exist_ok=True)
    fig.savefig(directory / f"{name}.png", metadata={"Software": "Matplotlib"})
    plt.close(fig)


def labels(ax, indexes):
    ax.set_yticks(range(len(indexes)), [f"{SLOTS[i]}   {methods[SLOTS[i]]}" for i in indexes])
    for i, label in zip(indexes, ax.get_yticklabels()):
        label.set_color(COLORS[i])
        label.set_fontweight("bold")
    ax.set_ylim(len(indexes) - .5, -.5)
    ax.tick_params(axis="both", length=0, pad=10)
    for j in range(3, len(indexes), 3):
        ax.axhline(j - .5, color=RULE, linewidth=1)


def validation():
    hits = {r["slot"]: r for r in rows("to_q.csv") if r["interval"] == "200"}
    best = hits["B1"]["best_reference"]
    q = read(BASE / "protocol/B-Q.json")["q"]
    fig = frame(1, "Communication to the full-model validation target",
                f"Two consecutive losses ≤ {q:.4f} nats/token. Costs include the second observation. Hatched bars stop at the cap without a hit.",
                height=10.5)
    for j, (color, desc) in enumerate([(BLUE, "Training"), (JADE, "Reconstruction"), ("#f5b85c", "Socket frames")]):
        x = [.045, .178, .35][j]
        fig.add_artist(Rectangle((x, .79), .014, .014, color=color, transform=fig.transFigure))
        fig.text(x + .021, .79, desc, fontsize=10.7)
    if best:
        cutoff = .8 * float(hits[best]["total"]) / 1e9
        fig.text(.53, .79, f"Dashed line = 80% of {best}   ·   {cutoff:.2f} GB", fontsize=10.7, color=RUST, weight="bold")
    for start, stop, bottom, height in [(0, 9, .31, .426), (9, 11, .135, .095)]:
        ax = fig.add_axes([.232, bottom, .397, height])
        indexes = range(start, stop)
        labels(ax, indexes)
        ax.grid(axis="x", color=RULE)
        ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        if not start:
            for x, title in [(.714, "Step"), (.794, "Loss"), (.873, "Total GB"), (.95, f"vs {best}" if best else "Ratio")]:
                fig.text(x, .752, title, weight="bold", fontsize=10.5, ha="right", color=FAINT)
            if best:
                ax.axvline(cutoff, linestyle=(0, (4, 3)), color=RUST, linewidth=1.6, zorder=5)
        for y, i in enumerate(indexes):
            slot = SLOTS[i]
            h = hits[slot]
            reached = h["attained"] == "True"
            row = h if reached else endpoints[slot]
            left = 0
            for col, color in zip(("training", "monitoring", "socket"), (BLUE, JADE, "#f5b85c")):
                val = float(row[col]) / 1e9
                ax.barh(y, val, height=.56, left=left, color=color, linewidth=0,
                        edgecolor="white", alpha=1 if reached else .43, hatch=None if reached else "////")
                left += val
            step = f"{int(row['step']):,}" if reached else f"cap {int(row['step']):,}"
            ratio = f"{float(h['ratio_vs_available']):.2f}×" if h["ratio_vs_available"] else "—"
            for x, value in zip((.714, .794, .873, .95), (step, f"{float(row['loss']):.4f}", f"{left:,.2f}", ratio)):
                fig.text(x, bottom + height * (1 - (y + .5) / (stop - start)), value,
                         va="center", ha="right", fontsize=11, color=INK if reached else FAINT,
                         weight="bold" if slot == best else "normal")
    fig.text(.045, .245, "Synchronous controls     /     separate GB scale", color=PURPLE, fontsize=10.6, weight="bold")
    finish(fig, "isovalidation_loss",
           "Modeled transfer in decimal GB, including step-zero reconstruction. Socket frames may be too small to see.\n"
           "Ratios use the cheapest qualifying DiLoCo arm. A missing ratio means the cost to target is unknown.")


def flops():
    points = [budget["flops", j] for j in range(3)]
    amounts = [float(p["B2"]["budget"]) / 1e15 for p in points]
    fig = frame(2, "Full-model loss at fixed training compute",
                "Dots show the last observed loss within each budget. The table gives the optimizer step used for each dot.")
    ax = fig.add_axes([.23, .16, .435, .56])
    labels(ax, range(11))
    ax.grid(axis="x", color=RULE, linewidth=.8)
    ax.set_xlabel("Monitor loss in nats/token    ·    lower is better", labelpad=11)
    for x, title in zip([.752, .84, .928], ["50%", "75%", "100%"]):
        fig.text(x, .737, title, ha="right", weight="bold", color=FAINT)
    for i, slot in enumerate(SLOTS):
        values = [float(p[slot]["loss"]) for p in points]
        ax.plot(values, [i] * 3, color="#b4c6d2", lw=2.3)
        for j, x in enumerate([.752, .84, .928]):
            row = points[j][slot]
            fig.text(x, .16 + .56 * (1 - (i + .5) / 11), f"{int(row['step']):,}",
                     ha="right", va="center", weight="bold" if j == 2 else "normal")
    for j, (pct, c, mark) in enumerate(zip((50, 75, 100), (RUST, BLUE, JADE), ("^", "s", "o"))):
        ax.scatter([float(points[j][k]["loss"]) for k in SLOTS], range(11), marker=mark,
                   s=150 if j == 1 else 90, color=c, edgecolors="white", zorder=3, linewidth=1,
                   label=f"{pct}%    {amounts[j]:.2f} PFLOPs")
    fig.legend(loc="upper left", bbox_to_anchor=(.036, .816), ncol=3, frameon=False, columnspacing=2.8)
    finish(fig, "isoflops",
           "The full budget is DiLoCo H100 at 2,400 steps. Training FLOPs are estimates. Relative rounding tolerance is 0.001%.\n"
           "The last two B11 points coincide at the step cap. See budgets.csv for exact FLOP use and budget differences.")


def communication():
    columns = [budget[k, j] for k in ("training", "total") for j in range(2)]
    fig = frame(3, "Full-model loss at fixed communication budgets",
                "Each cell shows loss in nats/token and the last affordable step. Budgets come from DiLoCo H100 at 1,200 and 2,400 steps.",
                height=10.8)
    ax = fig.add_axes([.232, .155, .715, .569])
    ax.set_xlim(0, 4)
    labels(ax, range(11))
    ax.set_xticks([])
    norm = TwoSlopeNorm(vmin=-.18, vcenter=0, vmax=.18)
    cmap = LinearSegmentedColormap.from_list("gap", ["#7bcdbd", "#f1f6fa", "#ffb497"])
    for x, title in [(.41, "Training only"), (.77, "Training + monitoring + socket frames")]:
        fig.text(x, .787, title, ha="center", weight="bold", fontsize=12)
    for j, points in enumerate(columns):
        limit = float(points["B2"]["budget"]) / 1e9
        fig.text(.232 + .715 * ((j + .5) / 4), .746, f"{limit:.4f} GB",
                 ha="center", weight="bold", color=FAINT)
        best = min(float(points[k]["loss"]) for k in REFS)
        for i, slot in enumerate(SLOTS):
            r = points[slot]
            if not r["step"]:
                bg, title, sub = "#edf0f2", "—", "no evaluation"
            else:
                val, step = float(r["loss"]), int(r["step"])
                bg = cmap(norm(val - best)) if step else "#e5e9ed"
                title = f"{val:.4f}"
                sub = f"step {step:,}" + ("   ·   cap" if r["at_cap"] == "True" else "")
            ax.add_patch(Rectangle((j + .007, i - .473), .986, .946, color=bg, linewidth=0))
            if r["loss"] and float(r["loss"]) == min(float(v["loss"]) for v in points.values() if v["loss"]):
                ax.add_patch(Rectangle((j + .028, i - .45), .944, .9, fill=False, edgecolor=JADE, linewidth=2))
            ax.text(j + .5, i - .126, title, ha="center", va="center", fontsize=12.6, weight="bold")
            ax.text(j + .5, i + .195, sub, ha="center", va="center", fontsize=9.4)
    ax.axvline(2, color="white", lw=7)
    for x, color, title in [(.045, "#7bcdbd", "Lower loss than best DiLoCo"),
                            (.31, "#ffb497", "Higher loss"), (.46, "#e5e9ed", "Step zero only")]:
        fig.add_artist(Rectangle((x, .104), .016, .016, facecolor=color, transform=fig.transFigure))
        fig.text(x + .021, .104, title, fontsize=10.5)
    fig.add_artist(Rectangle((.64, .104), .016, .016, fill=False, edgecolor=JADE, linewidth=2, transform=fig.transFigure))
    fig.text(.662, .104, "Lowest loss in column", fontsize=10.5)
    finish(fig, "isocommunication",
           "Color compares each cell with the lowest DiLoCo loss in its column. Shading saturates at a difference of 0.18 nats/token.\n"
           "Modeled decimal GB. The cap marks a completed trajectory that could fit its entire run inside the budget.")


def tokens():
    points = [budget["tokens", j] for j in range(6)]
    xs = [float(p["B2"]["budget"]) / 1e6 for p in points]
    fig = frame(4, "Full-model loss at equal training token counts",
                "Every point uses the same target tokens and paired data order. All panels share a loss scale. Lower is better.", height=10.6)
    axes = fig.subplots(2, 2, sharex=True, sharey=True)
    fig.subplots_adjust(left=.102, right=.965, top=.77, bottom=.15, wspace=.1, hspace=.32)
    limits = [float(p[k]["loss"]) for p in points for k in SLOTS]
    low, high = min(limits) - .12, max(limits) + .12
    for j, ax in enumerate(axes.flat):
        group = [j, j + 3, j + 6] if j < 3 else [9, 10]
        title = ["H = 50", "H = 100", "H = 200", "Synchronous controls   ·   H = 1"][j]
        ax.set_title(title, loc="left", weight="bold", fontsize=13, pad=11)
        for m, i in enumerate(group):
            slot = SLOTS[i]
            name = (["DiLoCo", "Combined 75%", "Combined 50%"][m] if j < 3 else methods[slot])
            ax.plot(xs, [float(p[slot]["loss"]) for p in points], marker=["o", "s", "^"][m],
                    color=COLORS[i] if j < 3 else [BLUE, PURPLE][m], linewidth=2.2, markersize=6.2,
                    markeredgecolor="white", markeredgewidth=.65, label=name)
        ax.set_ylim(low, high)
        ax.set_xticks(xs, [f"{x:.1f}" for x in xs])
        ax.tick_params(length=0, pad=8, labelsize=10.5)
        ax.grid(axis="y", color=RULE)
        ax.legend(loc="upper right", fontsize=10.1, frameon=False)
    fig.text(.028, .46, "Monitor loss   /   nats per token", rotation=90, va="center", color=FAINT)
    fig.text(.53, .081, "Training targets in millions", ha="center", color=FAINT)
    finish(fig, "isotokens",
           "Steps 400 through 2,400 in increments of 400. The learning rate follows cumulative compute, so it can differ at the same token count.")


if __name__ == "__main__":
    endpoints = {row["slot"]: row for row in rows("endpoints.csv")}
    methods = {k: v["method"] for k, v in endpoints.items()}
    budget = {}
    for row in rows("budgets.csv"):
        budget.setdefault((row["metric"], int(row["index"])), {})[row["slot"]] = row
    validation()
    flops()
    communication()
    tokens()

"""Stage E figures. Draw the verified training curves and the analysis tables as-is."""
from math import ceil, floor, log2, nan


INK = "#142c44"
NOTE = "#486075"
GRID = "#dae3ea"
FAINT = "#f0f4f7"
GOOD = "#00685a"
BAD = "#a53b13"
ARMS = {1: ("DiLoCo", "#2656a4", "o"), .75: ("75%", "#008271", "^"),
        .5: ("50%", "#c24b12", "s")}
INTERVALS = {50: "#2656a4", 100: "#008271", 200: "#c24b12", 400: "#8b469e"}


def _page(scale, title, subtitle, footer, height=8.6):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(13, height), facecolor="white")
    fig.text(.04, 1 - .46/height, title, fontsize=19, weight="bold", color=INK)
    fig.text(.96, 1 - .44/height, f"STAGE E    /    {scale}    /    SEED 101",
             ha="right", fontsize=10, weight="bold", color=NOTE)
    fig.text(.04, 1 - .80/height, subtitle, fontsize=11, color=NOTE)
    fig.text(.04, .24/height, footer, fontsize=10, color=NOTE)
    return fig


def _style(ax):
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="both", colors=NOTE, length=0, labelsize=9, pad=5)
    ax.grid(axis="y", color=GRID, linewidth=.75)
    ax.set_axisbelow(True)


def _trajectories(scale, profiles, curves, q4, metric):
    transfer = metric == "training"
    unit = 1e9 if transfer else 1e15
    xlabel = "Modeled training transfer (GB)" if transfer else "Estimated training compute (PFLOPs)"
    subtitle = ("Each marker is one full-model observation during training. "
                "The dashed line marks Q4. Initial losses appear above each panel.")
    note = ("Each panel has its own GB scale. Transfers model holder-group reductions."
            if transfer else "The same compute scale applies to every interval.")
    fig = _page(scale, f"Full-model loss by training {'transfer' if transfer else 'compute'}",
                subtitle, note + "   Evaluation costs are excluded.")
    axes = fig.subplots(2, 2, sharey=True, sharex=not transfer)
    fig.subplots_adjust(left=.09, right=.96, top=.795, bottom=.135, hspace=.38, wspace=.10)
    for h, ax in zip(INTERVALS, axes.flat):
        _style(ax)
        ax.axhline(q4, color=NOTE, lw=1.1, ls="--")
        ax.set_title(f"H{h}", loc="left", weight="bold", color=INK, fontsize=12, pad=9)
        for i, (coverage, (label, color, marker)) in enumerate(ARMS.items()):
            slot = next(s for s, p in profiles.items() if (p["H"], p["coverage"]) == (h, coverage))
            rows = curves.get(slot, [])
            trained = [r for r in rows if r["step"]]
            initial = f'{rows[0]["loss"]:.3f}' if rows else "missing"
            ax.text(.42 + .23*i, 1.055, f"{label}  {initial}", transform=ax.transAxes,
                    ha="center", color=color, fontsize=9, weight="bold")
            ax.plot([r[metric]/unit for r in trained], [r["loss"] for r in trained],
                    color=color, lw=1.6, marker=marker, ms=3.6, label=label)
    # Set the shared compute range only after drawing every panel. A missing
    # DiLoCo H50 would otherwise truncate later panels at the first arm's cap.
    for ax in axes.flat:
        ax.set_xlim(left=0)
    fig.supylabel("Monitor loss (nats/token)", x=.027, y=.46, fontsize=11, color=INK)
    fig.supxlabel(xlabel, y=.064, fontsize=11, color=INK)
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(.5, .90), ncol=3, frameon=False, labelcolor=INK)
    return fig


def _grid(fig, rect, profiles, headers, title=None):
    """A matrix of observations. Coordinates are (column, row), starting at top left."""
    ax = fig.add_axes(rect, xlim=(-.5, len(headers)-.5), ylim=(len(profiles)-.5, -.5))
    ax.set_axis_off()
    for j, header in enumerate(headers):
        ax.text(j, -.68, header, fontsize=10, color=INK, weight="bold",
                ha="center", va="bottom", linespacing=1.35)
    if title:
        ax.set_title(title, fontsize=12, color=INK, weight="bold", pad=39)
    for i, p in enumerate(profiles.values()):
        label, color, _ = ARMS[p["coverage"]]
        ax.text(-.57, i, f'{label}   H{p["H"]}', fontsize=9, weight="bold",
                ha="right", va="center", color=color)
        if i and i % 4 == 0:
            ax.axhline(i-.5, color=GRID, linewidth=1)
    return ax


def _cell(ax, x, y, text, detail=None, *, fill=FAINT, color=INK, border=False):
    from matplotlib.patches import Rectangle

    ax.add_patch(Rectangle((x-.491, y-.465), .982, .93, facecolor=fill,
                           edgecolor=INK if border else "none", lw=1.4))
    ax.text(x, y-(.165 if detail else 0), text, ha="center", va="center",
            fontsize=10, color=color, weight="bold" if border else "normal")
    if detail:
        ax.text(x, y+.195, detail, ha="center", va="center", fontsize=8.5, color=color)


def _shade(delta, saturation=.10):
    """Use a common signed scale across panels. Print untruncated values in the cells."""
    if not delta:
        return {}
    alpha = .06 + .29 * min(1, abs(delta) / saturation)
    if delta < 0:
        return dict(color="#004a3e", fill=(.02, .62, .52, alpha))
    return dict(color="#862e11", fill=(.96, .47, .20, alpha))


def _crossings(scale, profiles, targets, rows):
    fig = _page(scale, "Modeled training GB to each quality target",
                "Costs include the second qualifying observation. Signed savings compare each combined run with the cheapest qualifying DiLoCo.",
                "Outlines mark the selected minima. Color saturates at ±100%. × means unreached at the cap. Partial columns lack DiLoCo crossings.",
                height=9.3)
    index = {(r["slot"], r["target"]): r for r in rows}
    labels = []
    for q, loss in targets.items():
        record = index[next(iter(profiles)), q]
        ref = record["reference"]
        name = f'D H{profiles[ref]["H"]}' if ref else "No reference"
        if ref and not record["complete_references"]:
            name += " · partial"
        primary = " · primary" if q == "Q4" else ""
        labels.append(f"{q}{primary}   {loss:.4f}\n{name}")
    ax = _grid(fig, (.15, .068, .815, .748), profiles, labels)
    for i, slot in enumerate(profiles):
        for j, q in enumerate(targets):
            r = index[slot, q]
            if not r["attained"]:
                _cell(ax, j, i, "×" if r["status"] == "unreached" else "incomplete", color=NOTE)
                continue
            savings = r["savings"] if profiles[slot]["coverage"] < 1 else None
            detail = None if savings is None else f"{savings:+.1%}"
            chosen = slot in (r["reference"], r["best_combined"])
            _cell(ax, j, i, f'{r["training"]/1e9:,.2f}', detail, border=chosen,
                  **_shade(-savings if savings else None, saturation=1.))
    return fig


def _gaps(scale, profiles, targets, rows):
    fig = _page(scale, "Loss gaps at the qualifying observations",
                "Each cell shows combined minus DiLoCo loss in nats/token. Negative gaps favor combined. Each arm stops counting at its own crossing.",
                "C × and D × mark unreached combined and DiLoCo targets. A dash marks incomplete evidence. Color saturates at ±0.10 nats/token.",
                height=8.7)
    index = {(r["slot"], r["ref_H"], r["target"]): r for r in rows}
    combined = {s: p for s, p in profiles.items() if p["coverage"] < 1}
    for k, h in enumerate(INTERVALS):
        rect = (.12 + .48*(k % 2), .53 - .46*(k // 2), .372, .273)
        ax = _grid(fig, rect, combined, targets, f"DiLoCo H{h}")
        for i, slot in enumerate(combined):
            for j, q in enumerate(targets):
                r = index[slot, h, q]
                delta = r["loss_gap"]
                if delta is None:
                    missing = [name + (" ×" if r[key] == "unreached" else " —")
                               for name, key in (("C", "status"), ("D", "ref_status"))
                               if r[key] != "attained"]
                    _cell(ax, j, i, "  ".join(missing), color=NOTE)
                else:
                    _cell(ax, j, i, f"{delta:+.4f}", **_shade(delta))
    return fig


def _anchors(scale, rows, limit):
    from matplotlib.ticker import FixedLocator, StrMethodFormatter, NullLocator

    fig = _page(scale, "Training transfer to match an observed DiLoCo loss",
                "Each marker compares the first combined observation at least as good as one DiLoCo observation. This diagnostic uses a single loss.",
                "Crosses below each panel mark unmatched losses by H. Dashes in those rows mark missing evidence. Ratios use a log scale.",
                height=12.5)
    axes = fig.subplots(4, 2, sharex=True, sharey=True)
    fig.subplots_adjust(left=.10, right=.96, top=.853, bottom=.125, hspace=.65, wspace=.10)
    ratios = [1., limit] + [r["training_ratio"] for r in rows if r["matched"]]
    low, high = floor(log2(min(ratios))), ceil(log2(max(ratios)))
    ticks = [2**i for i in range(low, high+1)]
    stride = ceil(len(ticks)/9)
    for i, ref_h in enumerate(INTERVALS):
        for j, coverage in enumerate((.75, .5)):
            ax = axes[i, j]
            _style(ax)
            ax.set_title(f"Combined {coverage:.0%}   /   DiLoCo H{ref_h}", loc="left",
                         color=INK, fontsize=11, weight="bold")
            ax.set_yscale("log", base=2)
            ax.yaxis.set_major_locator(FixedLocator(ticks[::stride]))
            ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.set_ylim(min(ticks)*.85, max(ticks)*1.15)
            ax.set_xticks(range(2000, 10001, 2000))
            ax.set_xlim(100, 10300)
            ax.axhline(1, color=NOTE, lw=1)
            ax.axhline(limit, color=GOOD, lw=1.2, ls="--")
            for k, (h, color) in enumerate(INTERVALS.items()):
                series = [r for r in rows if (r["coverage"], r["H"], r["ref_H"]) == (coverage, h, ref_h)]
                ax.plot([r["anchor_step"] for r in series],
                        [r["training_ratio"] if r["matched"] else nan for r in series],
                        color=color, marker="o", ms=2.8, lw=1.25, label=f"H{h}")
                for status, marker in (("unmatched", "x"), ("incomplete", "_")):
                    xs = [r["anchor_step"] for r in series if r["status"] == status]
                    ax.plot(xs, [-.07-.065*k]*len(xs), transform=ax.get_xaxis_transform(),
                            marker=marker, color=color, ms=4, linestyle="none", clip_on=False)
            if not any(r["ref_H"] == ref_h and r["ref_step"] is not None for r in rows):
                ax.text(.5, .65, "Missing DiLoCo trajectory", transform=ax.transAxes,
                        ha="center", color=NOTE)
    for ax in axes[-1]:
        ax.tick_params(axis="x", pad=39)
    fig.supylabel("Training bytes ratio   ·   combined / DiLoCo", fontsize=11, color=INK, x=.024)
    fig.supxlabel("DiLoCo updates at the observed loss", fontsize=11, color=INK, y=.048)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(.34, .923), ncol=4, frameon=False, labelcolor=INK)
    fig.text(.58, .901, f"1 = parity      Dashed line = {limit:.2f}×", color=NOTE)
    return fig


def _winner(r, group, column):
    """Mark all exact loss ties even when analysis selects one slot deterministically."""
    slot = r[column]
    return slot is not None and r["loss"] is not None and r["loss"] == group[slot]["loss"]


def _budgets(rows, metric, scope):
    columns = {}
    for r in rows:
        if r["metric"] == metric and r["scope"] == scope:
            columns.setdefault(r["index"], {})[r["slot"]] = r
    return [columns[j] for j in sorted(columns)]


def _flops(scale, profiles, rows):
    fig = _page(scale, "Full-model loss at fixed training compute",
                "Each budget uses the latest observation within the FLOP allowance. Signed gaps compare combined to DiLoCo at the same H.",
                "The two ranges use different planned compute limits. Outlines mark every lowest loss across H within each coverage and budget.",
                height=9.7)
    for j, (scope, title) in enumerate((("all", "All coverages"), ("full_75", "DiLoCo and 75%"))):
        selected = {s: p for s, p in profiles.items() if scope == "all" or p["coverage"] >= .75}
        columns = _budgets(rows, "flops", scope)
        labels = [f'{r["fraction"]:.0%}\n{r["budget"]/1e15:,.1f}' for r in
                  (next(iter(group.values())) for group in columns)]
        depth = len(selected)*.06
        ax = _grid(fig, (.12 + .48*j, .78-depth, .37, depth), selected, labels, f"{title}   ·   PFLOPs")
        for i, slot in enumerate(selected):
            for x, group in enumerate(columns):
                r = group[slot]
                if r["loss"] is None:
                    _cell(ax, x, i, "—", color=NOTE)
                    continue
                gap = r["same_h_gap"] if r["coverage"] < 1 else None
                detail = f"{gap:+.4f}" if gap is not None else ("—" if r["coverage"] < 1 else None)
                _cell(ax, x, i, f'{r["loss"]:.4f}', detail, **_shade(gap),
                      border=_winner(r, group, "best_coverage"))
    fig.text(.61, .202, "Reading each cell", fontsize=12, weight="bold", color=INK)
    fig.text(.61, .17, "Loss in nats/token above the signed gap", color=NOTE)
    fig.text(.61, .14, "Negative gaps favor combined", color=GOOD)
    fig.text(.61, .11, "Positive gaps favor DiLoCo", color=BAD)
    fig.text(.61, .08, "Color saturates at ±0.10. Dashes mark missing data.", color=NOTE)
    return fig


def _communication(scale, profiles, rows, metric):
    from matplotlib.patches import Rectangle

    name = "modeled training transfer" if metric == "training" else "training NCCL operand"
    fig = _page(scale, f"Full-model loss by {name} budget",
                "Budgets count equivalent DiLoCo synchronizations. Cells give loss and spending. Darker cells mark lower loss within each column.",
                "Marks include exact ties within each method. Bars show budget used. Cap means the 10,000-step endpoint. Dashes indicate missing runs.",
                height=10.2)
    fig.text(.04, .88, "Outline   Lowest available loss", color=INK, weight="bold")
    fig.text(.42, .88, "●   Lowest loss among trajectories that reach the budget", color=GOOD, weight="bold")
    columns = _budgets(rows, metric, "all")
    labels = [f'{r["communication_rounds"]} ×\n{r["budget"]/1e9:,.2f} GB'
              for r in (next(iter(group.values())) for group in columns)]
    ax = _grid(fig, (.15, .065, .815, .75), profiles, labels)
    for j, group in enumerate(columns):
        losses = [r["loss"] for r in group.values() if r["loss"] is not None]
        for i, slot in enumerate(profiles):
            r = group[slot]
            if r["loss"] is None:
                _cell(ax, j, i, "—", color=NOTE)
                continue
            used = r["fraction_used"]
            detail = "step zero" if r["step_zero_only"] else f"{used:.1%}"
            if r["at_cap"]:
                detail += "  ·  cap"
            span = max(losses) - min(losses)
            depth = (max(losses)-r["loss"])/span if span else 0
            _cell(ax, j, i, f'{r["loss"]:.4f}', detail, border=_winner(r, group, "best_method"),
                  fill=(.20, .55, .80, .045 + .25*depth))
            ax.add_patch(Rectangle((j-.45, i+.36), .90*used, .055, color="#5685a7", lw=0))
            if r["reaches_budget"] and _winner(r, group, "restricted_method"):
                ax.text(j+.36, i-.165, "●", fontsize=10, ha="center", va="center", color=GOOD)
    return fig


def render(base, scale, profiles, curves, frozen, rules, tables):
    """Write one scale's figures without looking up any run files or holdout data."""
    from matplotlib import rc_context

    directory = base / "plots"
    directory.mkdir(parents=True, exist_ok=True)
    targets = frozen["targets"]
    figures = [
        ("Full-model loss over modeled training transfer", "transfer.png",
         _trajectories, profiles, curves, targets["Q4"], "training"),
        ("Training GB and savings at Q1–Q5", "costs.png", _crossings, profiles, targets, tables["to_q"]),
        ("Actual qualifying loss gaps", "gaps.png", _gaps, profiles, targets, tables["at_q"]),
        ("Transfer ratios at matched observed losses", "matched.png",
         _anchors, tables["anchors"], rules["max_bytes_ratio"]),
        ("Full-model loss over training compute", "compute.png",
         _trajectories, profiles, curves, targets["Q4"], "flops"),
        ("IsoFLOPs at both sets of budgets", "flops.png", _flops, profiles, tables["budgets"]),
        ("IsoCommunication by modeled training transfer", "communication.png",
         _communication, profiles, tables["budgets"], "training"),
        ("IsoCommunication by training NCCL operands", "operands.png",
         _communication, profiles, tables["budgets"], "operands_training"),
    ]
    with rc_context({"font.family": "DejaVu Sans", "font.size": 10}):
        for _, filename, draw, *args in figures:
            fig = draw(scale, *args)
            fig.savefig(directory / filename, dpi=145)
            fig.clear()
    return [(title, filename) for title, filename, *_ in figures]

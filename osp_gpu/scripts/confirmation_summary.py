"""Stage D Markdown generated from verified training and optional holdout evidence."""
from statistics import median


def number(value, pattern=".4f", divisor=1):
    return "—" if value is None else format(value / divisor, pattern)


def flag(passed):
    return "—" if passed is None else "Pass" if passed else "Unmet"


def overview(data):
    lines = []
    for m in ("B", "C"):
        choice = data["choices"][m]
        scale = data["protocol"]["models"][m]["scale"]
        winner = choice["winner"]
        if not winner:
            lines.append(f"**{scale}** had no eligible combined screening arm. No confirmation was scheduled.")
            continue
        group = [r for r in data["tables"]["ratios"] if r["scale"] == scale]
        rows = [r for r in group if r["training"] is not None and r["qualified_references"] == 3]
        arm = next(r for r in data["tables"]["endpoints"] if r["slot"] == winner)
        text = (f"**{scale} · {winner}** used {arm['coverage']:.0%} coverage and H{arm['H']}. "
                f"The [frozen target](protocol/{m}-Q.json) was **{choice['q']:.6f}** nats/token. ")
        if len(rows) < 3:
            text += (f"{len(rows)} of three seeds have four qualifying arms. "
                     "The all-seed training comparison is unavailable. ")
        else:
            transfer, operands, flops, tokens = (median(r[k] for r in rows) for k in
                                                 ("training", "operands_training", "flops", "tokens"))
            text += (f"The median modeled training transfer ratio was **{transfer:.3f}×**. "
                     f"Combined training used fewer modeled bytes in {sum(r['training'] < 1 for r in rows)}/3 seeds. "
                     f"Median ratios were {operands:.3f}× for training NCCL operands, "
                     f"{flops:.3f}× for training FLOPs and {tokens:.3f}× for training targets. ")
        if data["stage"] == "D-holdout":
            verdict = data["decisions"][m]
            text += f"The joint result was **{verdict['status']}**."
            if "paired_quality" in verdict:
                n = sum(r["passed"] for r in verdict["paired_quality"].values())
                dominates = sum(r["d200_dominates"] for r in verdict["seeds"].values())
                limits = ("met both resource limits" if verdict["resources_pass"]
                          else "exceeded at least one resource limit")
                text += (f" The arm {'met' if verdict['communication_pass'] else 'missed'} the transfer requirement "
                         f"and {limits}. "
                         f"{n}/3 paired quality checks passed. D200 dominated in {dominates}/3 seeds.")
        lines.append(text.strip())
    return lines


def training(data):
    table = data["tables"]
    lines = [
        "## Cost through the second qualifying observation", "",
        "Divide each combined cost by the cost of the qualifying DiLoCo arm with the fewest modeled training "
        "bytes on that seed. The same denominator arm applies across columns. A positive monitor gap means "
        "combined loss was higher at qualification. A ratio with fewer than three references is descriptive only.",
        "", "| Scale | Seed | Combined | Cheapest | Refs | Transfer | Operands | FLOPs | Targets | Monitor gap |",
        "|---|---:|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in table["ratios"]:
        ref = r["reference"].split("-")[-1] if r["reference"] else "—"
        vals = " | ".join(number(r[k], ".3f") for k in ("training", "operands_training", "flops", "tokens"))
        lines.append(f"| {r['scale']} | {r['seed']} | {r['combined'].split('-')[-1]} | {ref} | "
                     f"{r['qualified_references']}/3 | {vals} | {number(r['monitor_gap'], '+.5f')} |")
    lines += ["", "![Training ratios by scale and seed](plots/ratios.png)", "",
              "Require the median modeled transfer ratio to be at most 0.80 with every ratio below 1. "
              "Median training FLOP and target ratios must be at most 1.10 and 1.80. A synchronized tensor "
              "of size *s* with *k* holders costs 2(*k*−1)*s* modeled bytes and *k*·*s* submitted NCCL "
              "operand bytes. Physical link traffic is unknown.", "",
              "## Full-model monitor endpoints", "",
              "![Training bytes and final monitor gaps from Q](plots/qualification.png)", "",
              "| Run | Order | Outcome | Step | Last two losses | GB | Operand GB | PFLOPs | Targets, M |",
              "|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    for r in table["endpoints"]:
        name = r["name"]
        label = name if r["status"] == "missing" else f"[{name}](runs/{name}/)"
        outcome = {"attained": "Reached Q", "step_cap": "Miss at cap", "missing": "Unavailable"}[r["status"]]
        lines.append(f"| {label} | {r['position']} | {outcome} | {number(r['step'], ',.0f')} | "
                     f"{number(r['preceding_loss'])}, {number(r['loss'])} | "
                     f"{number(r['training'], '.2f', 1e9)} | {number(r['operands_training'], '.2f', 1e9)} | "
                     f"{number(r['flops'], '.2f', 1e15)} | {number(r['tokens'], '.2f', 1e6)} |")
    lines += ["", "Order is the frozen position within each model and seed. Decimal GB are cumulative through "
              "the displayed endpoint. Costs at a missed cap do not enter ratios. Missing evidence contributes "
              "no training or quality result. See [endpoints](endpoints.csv) and [ratios](ratios.csv)."]
    return "\n".join(lines)


def holdout(data):
    metrics = data["tables"]["holdout"]
    count = sum(row["loss"] is not None for row in metrics)
    lines = [
        "## Once-only holdout check", "",
        f"Verified {count}/{len(metrics)} frozen checkpoint evaluations. Each scored 524,288 held-out targets. "
        "The [holdout table](holdout.csv) contains absolute losses and perplexities, including diagnostic "
        "endpoints that missed Q. Only qualifying pairs enter the differences below.",
        "", "![Held-out differences by seed and reference](plots/holdout.png)", "",
        "| Scale | Reference | 202 | 303 | 404 | Mean | Sample SD | 90% upper | Max | Check |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in data["tables"]["paired"]:
        vals = " | ".join(number(r[k], "+.5f" if k != "sd" else ".5f")
                          for k in ("seed_202", "seed_303", "seed_404", "mean", "sd", "upper", "maximum"))
        lines.append(f"| {r['scale']} | D{r['H']} | {vals} | {flag(r['passed'])} |")
    lines += ["", "For each reference, subtract DiLoCo loss from combined loss in nats/token. Require the "
              "mean plus 1.8856 times the sample SD divided by √3 to be at most 0.02 and every difference "
              "to be at most 0.04. Three seeds give limited precision. A wide bound can leave the quality "
              "claim unresolved even when all observed differences are small. Partial means are descriptive. "
              "Bounds and decisions require all four eligible endpoints and holdouts in every seed.", "",
              "D200 dominance separately requires no higher modeled training transfer, training FLOPs, monitor "
              "loss or holdout loss than the chosen combined arm on the same seed. See the [paired checks](paired.csv), "
              "[decisions](decisions.json), [selection hashes](protocol/holdouts.json) and [exported evidence](holdout/)."]
    return "\n".join(lines)


def markdown(base, data):
    complete = data["stage"] == "D-holdout"
    text = ["# Stage D · Independent confirmation on English C4",
            f"**{data['decisions']['decision']}**" if complete else
            "**Training comparison only.** The final decision requires the once-only holdout checks.",
            *overview(data)]
    if (base / "FINDINGS.md").is_file():
        text.append((base / "FINDINGS.md").read_text().strip())
    text.append("The [seed-101 selections](protocol/selections.json) fixed the coverage, interval and target "
                "before seeds 202, 303 and 404. Each arm stopped after the first two consecutive full-model "
                "monitor losses at or below Q, 200 local updates apart, or at its step cap. All arms used "
                "65,536 training targets per update and the same linear warmup from 0.0000004 to 0.0004 "
                "over 1,000 updates, followed by a constant rate. Only training costs enter the ratios. "
                "Validation and reconstruction costs remain separate diagnostics in each monitor CSV.")
    if data["tables"]["endpoints"]:
        text.append(training(data))
        if complete:
            text.append(holdout(data))
    cmd = f"python -m osp_gpu.scripts.confirmation_report --directory osp_gpu/reports/stress_d --stage {data['stage']}"
    text += ["## Reproduction",
             "The [plan](../../RESEARCH_PLAN.md), [matrix](protocol/matrix.json), [run logs](runs/) and "
             "[TensorBoard events](tensorboard/) document the study. From the repository root, verify "
             "the exported tables with Python or rebuild the figures with Matplotlib. The commands read "
             "exported metrics only and never launch evaluation.",
             f"```sh\n{cmd} --verify\n{cmd}\n```"]
    return "\n\n".join(text) + "\n"

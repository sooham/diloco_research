"""Write the screening report directly from the verified training tables."""
import json


def change(ratio):
    if ratio == 1:
        return "the same"
    return f"{abs(ratio - 1):.1%} {'lower' if ratio < 1 else 'higher'}"


def result(rows, names, rules):
    ref = rows[0]["best_reference"]
    combined = rows[0]["selected_combined"]
    parts = []
    if not rows[0]["complete_references"]:
        parts.append("**Incomplete reference comparison.** At least one DiLoCo arm did not qualify. "
                     "Any ratio applies only to the available references.")
    if not combined:
        parts.append("**No combined configuration attained the target within its step cap.**")
    elif not ref:
        parts.append(f"**{combined}** used the fewest training bytes among qualifying combined arms. "
                     "No eligible DiLoCo denominator is available.")
    else:
        hits = {r["slot"]: r for r in rows}
        d, c = hits[ref], hits[combined]
        ratio = c["ratio_vs_available"]
        parts.append(f"**{combined} ({names[combined]})** reached the full-model quality target "
                     f"at step {c['step']:,} with **{c['training'] / 1e9:.2f} GB** of modeled training traffic. "
                     f"**{ref} ({names[ref]})** was the cheapest qualifying DiLoCo reference at "
                     f"{d['training'] / 1e9:.2f} GB through step {d['step']:,}. "
                     f"The combined arm's modeled training traffic was **{change(ratio)}** "
                     f"({ratio:.3f}×).")
        if d["complete_references"]:
            threshold = rules["max_median_bytes_ratio"]
            conclusion = "meets" if ratio <= threshold else "misses"
            parts.append(f"This seed {conclusion} the proposed {1 - threshold:.0%} saving in modeled training transfer. "
                         f"The threshold corresponds to {threshold * d['training'] / 1e9:.2f} GB.")
        parts.append(f"Through qualification, {combined}'s estimated training compute was "
                     f"{change(c['flops'] / d['flops'])} and its training token count was "
                     f"{change(c['tokens'] / d['tokens'])} relative to {ref}. "
                     f"Its training NCCL operand volume was "
                     f"{change(c['operands_training'] / d['operands_training'])} "
                     f"({c['operands_training'] / 1e9:.2f} versus {d['operands_training'] / 1e9:.2f} GB).")
    return " ".join(parts)


def quality_table(hits, names, frozen, interval):
    losses = ", ".join(f"{k} {v:.6f}" for k, v in frozen["losses"].items())
    text = [
        "## Training costs to the full-model target",
        "",
        f"The step-1,600 DiLoCo losses were {losses} nats/token. Their median plus 0.02 gives the "
        f"[frozen target](protocol/{hits[0]['slot'][0]}-Q.json) of **{frozen['q']:.6f}**. "
        f"Qualification requires two consecutive observations at or below the target. "
        f"Costs include training through the second observation. H counts local updates between synchronizations.",
        "",
        "| Arm | Qualifying steps | Loss at second | Training GB | Ratio | Training PFLOPs | Training targets, M |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in hits:
        k = r["slot"]
        prefix = f"| [{k} · {names[k]}](runs/{k}/) |"
        if not r["attained"]:
            text.append(prefix + " Miss at cap | — | — | — | — | — |")
            continue
        ratio = f"{r['ratio_vs_available']:.3f}×" if r["ratio_vs_available"] is not None else "—"
        text.append(f"{prefix} {r['step'] - interval:,}–{r['step']:,} | {r['loss']:.4f} | "
                    f"{r['training'] / 1e9:,.2f} | {ratio} | {r['flops'] / 1e15:.2f} | {r['tokens'] / 1e6:.2f} |")
    text.extend(["", "Ratios use the cheapest qualifying DiLoCo reference. Selection among combined arms "
                 "minimizes modeled training bytes, then training FLOPs, training tokens and finally slot ID. "
                 "The [cost table](to_q.csv) also reapplies the rule to the 400- and 800-step grids as "
                 "sensitivity checks. Only the available observations change in those checks."])
    return "\n".join(text)


def budget_section(rows, controls):
    """Tabulate which families did best on the grid and indicate exact observation steps."""
    groups = {}
    for row in rows:
        if row["metric"] != "operands_training":
            groups.setdefault((row["metric"], row["index"]), []).append(row)
    text = [
        "## Three training budgets",
        "",
        "All losses are full-model monitor losses in nats/token. Lower is better. Each cell gives "
        "the lowest loss in its family at the last available observation within that budget, with "
        "the slot and step. Different rows may favor different configurations.",
        "",
        "| Training budget | Best DiLoCo | Best combined |" + (" DDP | SDP 50% |" if controls else ""),
        "|---|---|---|" + ("---|---|" if controls else ""),
    ]
    for (metric, index), group in groups.items():
        b = group[0]["budget"]
        label = {"flops": f"{b / 1e15:.2f} PFLOPs", "training": f"{b / 1e9:.2f} GB",
                 "tokens": f"{b / 1e6:.2f}M tokens"}[metric]
        parts = [group[:3], group[3:9]]
        if controls:
            parts.extend([group[9:10], group[10:11]])
        cells = []
        for part in parts:
            r = min(part, key=lambda p: p["loss"])
            cells.append(f"{r['slot']} · {r['loss']:.4f} at {r['step']:,}")
        text.append("| " + " | ".join([label, *cells]) + " |")
    text.extend(["", "The [budget table](budgets.csv) reports the actual consumption and signed difference "
                 "(actual minus budget) for every arm, including a separate cross-check with training NCCL "
                 "operand budgets. A step-zero entry means no trained observation fit the budget. "
                 "A capped run may leave part of a budget unused. There is no interpolation."])
    return "\n".join(text)


def end_table(ends):
    rows = ["| Run | Final step | Loss | Training GB | Training operand GB | Training PFLOPs | Training targets, M |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for r in ends:
        rows.append(f"| {r['slot']} · {r['method']} | {r['step']:,} | {r['loss']:.4f} | "
                    f"{r['training'] / 1e9:,.2f} | {r['operands_training'] / 1e9:,.2f} | "
                    f"{r['flops'] / 1e15:.2f} | {r['tokens'] / 1e6:.2f} |")
    return "\n".join(rows)


def markdown(base, stage, data):
    matrix = json.loads((base / "protocol/matrix.json").read_text())
    proto = matrix["protocol"]
    scale = proto["models"][stage]["scale"]
    interval = proto["evaluation"]["interval"]
    frozen = json.loads((base / "protocol" / f"{stage}-Q.json").read_text())
    names = {r["slot"]: r["method"] for r in data["endpoints"]}
    hits = [r for r in data["to_q"] if r["interval"] == interval]
    title = f"Phase {stage} · {scale} training budgets on English C4 · seed {proto['screen_seed']}"
    limits = data["endpoints"][1]["flops"] / 1e15
    profiles = matrix["screens"]
    passes = [profiles[stage + index]["modeled_per_monitor"] for index in ("4", "7")]
    details = base / "FINDINGS.md"
    sections = [
        f"# {title}",
        result(hits, names, proto["analysis"]),
        "This is an exploratory single-seed screen under the [revised plan](../../RESEARCH_PLAN.md). "
        "The training-only rule was adopted after earlier screening data were seen. Independent "
        "confirmation and held-out quality remain open.",
    ]
    if details.is_file():
        sections.append(details.read_text().strip())
    sections.extend([
        quality_table(hits, names, frozen, interval),
        "The [additional loss check](reference_loss.csv) compares each combined arm with each "
        "DiLoCo reference at the loss actually observed on its second qualifying evaluation. "
        "It uses the first single combined observation at least that good and reports the ratios "
        "of training costs at those two observations. Empty match fields indicate an unavailable "
        "reference or no match by the cap. This post hoc diagnostic leaves selection unchanged.",
        budget_section(data["budgets"], stage == "B"),
        "### IsoFLOPs",
        f"Full compute is DiLoCo H100 through 2,400 updates ({limits:.6f} PFLOPs). "
        "The 50%, 75% and 100% comparisons allow 0.001% relative rounding tolerance for training FLOPs only.",
        "![Monitor loss against three training compute budgets by arm](plots/isoflops.png)",
        "### IsoCommunication",
        "Modeled training payload budgets use DiLoCo H100 after 1,200 and 2,400 updates. "
        "For each synchronized FP32 tensor with size *s* and *k* holders, the model charges "
        "2(*k*−1)*s* bytes. NCCL training operands count *k* · *s*. Synchronous controls also "
        "reduce an FP64 norm scalar. GB are decimal. Physical link traffic is unknown.",
        "![Loss and budget use for two training communication budgets](plots/isocommunication.png)",
        "### IsoTokens",
        "All arms saw the same paired order without cycling. Four ranks each used 16 sequences of length "
        "1,024 per local update for 65,536 global training targets. Every arm used the same learning "
        "rate at matched token counts. The rate increased linearly from 0.0000004 at update 1 to "
        "0.0004 at update 1,000 and stayed at 0.0004 thereafter. Only local optimizer updates "
        "advanced the schedule. AdamW used betas 0.9 and 0.95 and a gradient clipping norm of 1.0.",
        "![Loss at six matched training token counts](plots/isotokens.png)",
        "## Completed trajectories",
        f"All {len(names)} runs continued to their step caps. The [endpoint table](endpoints.csv) covers "
        f"{sum(r['rounds'] for r in data['endpoints']):,} synchronization rounds. "
        f"The [run logs](runs/) contain {len(data['diagnostics'])} monitor observations.",
        end_table(data["endpoints"]),
        "## Evaluation diagnostics and reproducibility",
        f"At step zero and every {interval} updates, the full model scored 524,288 monitor targets. "
        f"For partial models, rank 0 alone received the missing blocks and scored the full validation selection. "
        f"Each pass transferred {passes[0]:,} bytes at 75% coverage and {passes[1]:,} bytes at 50%. "
        "The transfer payload counts each send once. The diagnostic operand counter includes both endpoints. "
        "Full-coverage workers scored disjoint slices using their existing weights.",
        "Only training targets, training FLOPs and training tensor communication count toward the budgets. "
        "The [diagnostic table](diagnostics.csv) records cumulative monitor and subnetwork scoring costs "
        "separately, alongside optimizer summaries for the preceding observation window. "
        "Reconstruction, evaluation, control traffic, checkpointing, timing and memory never rank methods. "
        "The [matrix](protocol/matrix.json) binds costs, source hashes, configs and assignments. "
        "The [TensorBoard events](tensorboard/) mirror each run. Verification checks the optimizer "
        "configuration and the learning rate recorded at the end of every synchronization round.",
        "From the repository root, verify the tables with Python 3.12 or reproduce the figures with "
        "Matplotlib 3.11.2 and NumPy 2.5.5.",
        f"```sh\nDIR=osp_gpu/reports/stress_{stage.lower()}_{scale.lower()}\n"
        f'python -m osp_gpu.scripts.stress_report --stage {stage} --directory "$DIR" --verify\n'
        f'python -m osp_gpu.scripts.stress_report --stage {stage} --directory "$DIR"\n'
        'tensorboard --logdir "$DIR/tensorboard" --host 127.0.0.1\n```',
    ])
    return "\n\n".join(sections) + "\n"

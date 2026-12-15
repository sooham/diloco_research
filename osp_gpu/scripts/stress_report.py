"""Verify published Stage B or C evidence and reproduce the training-budget analysis.

From the repository root, with no device, dataset, network or holdout access:

    python -m osp_gpu.scripts.stress_report --stage B --directory osp_gpu/reports/stress_b_150m

The default writes the tables, figures and README. Use --tables-only to refresh
just the tables, or --verify for a read-only reconciliation including the tables.
Only figure rendering requires Matplotlib. The inputs are never rewritten.
"""
import argparse
import csv
from hashlib import sha256
import io
import json
import math
from pathlib import Path
from statistics import mean, median

from ..metrics import evaluation_flops, training_flops
from ..utils import canonical, file_hash


TRAINING_POINT = ("step", "rounds", "loss", "perplexity", "tokens", "flops", "training", "operands_training")
PEAK_LR = 0.0004
WARMUP_UPDATES = 1000


def read(path):
    return json.loads(path.read_text())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify_optimizer(slot, training, config):
    """Check the assigned and independently resolved training settings."""
    schedule = config["lr_schedule"]
    optimizer = config["optimizer"]
    require(all(training[k] == config[k] for k in ("lr", "lr_schedule", "grad_clip_norm", "optimizer"))
            and training.get("compute_schedule") is None and config["compute_schedule"] is None
            and config["lr"] == PEAK_LR and schedule["type"] == "constant"
            and schedule["warmup_steps"] == WARMUP_UPDATES
            and config["grad_clip_norm"] == 1.0 and optimizer["type"] == "adamw"
            and optimizer["betas"] == [0.9, 0.95],
            f"{slot} unexpected optimizer or learning-rate schedule")


def verify_round_rates(slot, rounds):
    """The stored rate is for the last local update of each round, starting at 1."""
    for row in rounds:
        step = row["step"]
        expected = PEAK_LR * min(step, WARMUP_UPDATES) / WARMUP_UPDATES
        actual = row["summary"].get("lr")
        require(isinstance(actual, (int, float)) and math.isclose(actual, expected, rel_tol=1e-13),
                f"{slot} unexpected learning rate at step {step}: {actual} vs {expected}")


def reconcile_counters(counters, profile, rounds, observations, tensors_missing, where):
    """Check both endpoints of each monitor transfer independently of training."""
    operands = profile["operands_per_sync"] * rounds
    payload = profile["modeled_per_monitor"] * observations
    hist = counters["nccl_size_histogram"]
    require(counters["nccl_training_operand_bytes"] == operands
            and counters.get("nccl_monitor_send_bytes", 0) == payload
            and counters.get("nccl_monitor_receive_bytes", 0) == payload
            and counters.get("nccl_monitor_operand_bytes", 0) == 2 * payload
            and counters.get("nccl_monitor_calls", 0) == 2 * tensors_missing * observations
            and counters["nccl_collective_operand_bytes"] == operands + 2 * payload
            and sum(int(k) * v for k, v in hist.items()) == operands + 2 * payload
            and sum(hist.values()) == counters["nccl_collective_calls"]
            and sum(counters["by_category"].values()) == counters["socket_application_bytes"],
            f"{where} communication counters do not reconcile")


def verify_run(base, matrix, slot, data_hash):
    run = base / "runs" / slot
    spec_path = base / "protocol" / f"{slot}.json"
    spec = read(spec_path)
    report = read(run / "report.json")
    config = report["config"]
    attempt = read(run / "attempt.json")
    ledger = read(run / "ledger.json")
    profile = matrix["screens"][slot]
    protocol = matrix["protocol"]
    model = protocol["models"][slot[0]]
    require(report["status"] == attempt["status"] == ledger["status"] == "complete"
            and not report["communication_is_lower_bound"] and attempt["reason"] == "step_cap"
            and attempt["elapsed"] <= profile["seconds"]
            and report["steps"] == profile["steps"] == attempt["steps"]
            and report["round"] == profile["rounds"] == report["steps"] // profile["H"],
            f"{slot} incomplete, preserve as incomplete")
    binding = sha256(canonical(dict(config=config, spec=spec))).hexdigest()
    require(file_hash(spec_path) == matrix["configs"][slot] == attempt["config"]
            and spec == ledger["spec"] == read(run / "run.json")
            and attempt["binding"] == ledger["binding"] == report["binding"] == binding
            and attempt["report"] == ledger["report_hash"] == file_hash(run / "report.json")
            and attempt["rounds"] == file_hash(run / "rounds.jsonl")
            and report["checkpoint_manifest_hash"] == file_hash(run / "checkpoint-manifest.json"),
            f"{slot} configuration or evidence mismatch")
    require(config["seed"] == protocol["screen_seed"] and config["data_hash"] == data_hash
            and config["num_workers"] == 4 and config["batch_size"] == protocol["sequences_per_gpu"]
            and config["microbatch_size"] == model["microbatch"] and profile["scale"] == model["scale"]
            and all(config[k] == profile[k] for k in ("arm", "coverage", "H", "P", "P_i"))
            and config["evaluation_segments"] == protocol["evaluation"]["segments"]
            and config["block_holders"] == spec["experiment"]["assignment"]["block_holders"]
            and config["model"]["n_layer"] == 12 and not spec["run"]["allow_data_reuse"],
            f"{slot} unexpected training configuration")
    verify_optimizer(slot, spec["training"], config)
    # Independently price every unique parameter. The synchronous controls
    # additionally reduce one FP64 norm scalar on all four ranks.
    training = 0 if config["local_updates"] else 48
    missing = 0
    for name, holders in config["holders"].items():
        size = 4 * math.prod(config["shapes"][name])
        training += 2 * (len(holders) - 1) * size
        if 0 not in holders:
            missing += size
    require(training == profile["modeled_per_sync"]
            and profile["operands_per_sync"] == config["nccl_training_operand_bytes_per_round"]
            and missing == profile["modeled_per_monitor"] == 4 * (config["P"] - config["P_i"][0])
            and missing == config["nccl_monitor_payload_bytes_per_evaluation"]
            and 2 * missing == profile["operands_per_monitor"] == config["nccl_monitor_operand_bytes_per_evaluation"]
            and config.get("monitor_rank") == (0 if missing else None),
            f"{slot} tensor sizes disagree with the frozen profile")
    return report


def diagnostics(window):
    """Summarize training in the interval ending at the monitor observation."""
    blocks = [v for r in window for k, v in r["blocks"].items() if k.startswith("blocks.")]
    cosines = [b["norm_weighted_pair_cosine"] for b in blocks if b["norm_weighted_pair_cosine"] is not None]
    drift = [d for b in blocks for d in b["drift"] if d is not None]
    return dict(train_loss=mean(r["mean_loss"] for r in window) if window else None,
                lr=window[-1]["lr"] if window else None,
                clipped_fraction=mean(r["clipped_fraction"] for r in window) if window else None,
                mean_block_cosine=mean(cosines) if cosines else None,
                mean_block_drift=mean(drift) if drift else None)


def read_observations(base, slot, report, profile, interval):
    """Generate distinct training and diagnostic rows after verifying the raw logs."""
    folder = base / "runs" / slot
    config = report["config"]
    h = config["H"]
    length = config["model"]["block_size"]
    batch = config["num_workers"] * config["batch_size"] * length
    targets = config["evaluation_segments"] * length
    missing = [i for i, holders in enumerate(config["block_holders"]) if 0 not in holders]
    tensors_missing = sum(0 not in holders for holders in config["holders"].values())
    evaluations = report["evaluations"]
    with (folder / "monitor.csv").open() as handle:
        exported = list(csv.DictReader(handle))
    with (folder / "rounds.jsonl").open() as handle:
        rounds = [json.loads(line) for line in handle]
    require([r["step"] for r in rounds] == list(range(h, report["steps"] + 1, h))
            and all(r["summary"]["tokens"] == batch * h for r in rounds)
            and [e["step"] for e in evaluations] == list(range(0, report["steps"] + 1, interval))
            and len(exported) == len(evaluations) and interval % h == 0
            and batch == profile["tokens_per_step"] and targets == profile["evaluation_tokens_per_monitor"]
            and report["training_targets"] == report["steps"] * batch == profile["tokens"]
            and report["modeled_training_transfer_bytes"] == profile["modeled_per_sync"] * len(rounds)
            and report["estimated_training_flops"] == profile["flops"],
            f"{slot} round log, evaluation grid or training endpoint mismatch")
    verify_round_rates(slot, rounds)
    reconcile_counters(report["communication"], profile, len(rounds), len(evaluations), tensors_missing, slot)
    extra_flops = extra_tokens = eval_flops = 0
    for n, (e, row) in enumerate(zip(evaluations, exported), 1):
        step = e["step"]
        where = f"{slot} step {step}"
        count = step // h
        reconcile_counters(e["communication"], profile, count, n, tensors_missing, where)
        require(e["split"] == "monitor" and e["target_count"] == targets
                and e["target_unit"] == "token" and math.isfinite(e["loss"])
                and e["training_targets"] == batch * step
                and e["modeled_training_transfer_bytes"] == profile["modeled_per_sync"] * count
                and e["estimated_training_flops"] == training_flops(config, step)
                and e["estimated_evaluation_flops"] == evaluation_flops(config, targets)
                == profile["evaluation_flops_per_monitor"],
                f"{where} invalid loss or FLOP accounting")
        if missing:
            require(e.get("monitor_rank") == 0 and e["device"] == config["devices"][0]
                    and e["monitor_missing_blocks"] == missing
                    and e["diagnostic_target_count"] == targets
                    and len(e["subnetwork_slice_losses"]) == len(e["full_slice_losses"]) == 4
                    and math.isclose(mean(e["full_slice_losses"]), e["loss"], abs_tol=1e-6),
                    f"{where} invalid rank-zero evaluation")
        eval_flops += e["estimated_evaluation_flops"]
        extra_flops += e.get("estimated_diagnostic_flops", 0)
        extra_tokens += e.get("diagnostic_target_count", 0)
        # This is the full set of quantities visible to the comparison code.
        point = dict(step=step, rounds=count, loss=e["loss"], perplexity=e["perplexity"],
                     tokens=batch * step, flops=e["estimated_training_flops"],
                     training=profile["modeled_per_sync"] * count,
                     operands_training=e["communication"]["nccl_training_operand_bytes"])
        separate = dict(evaluation_tokens=n * targets, evaluation_flops=eval_flops,
                        diagnostic_tokens=extra_tokens, diagnostic_flops=extra_flops,
                        monitoring=n * profile["modeled_per_monitor"],
                        operands_monitor=n * profile["operands_per_monitor"])
        require(all(json.loads(row[k]) == v for k, v in (point | separate).items()),
                f"{where} monitor export disagrees with report")
        subloss = mean(e["subnetwork_slice_losses"]) if missing else None
        window = [r["summary"] for r in rounds[count - interval // h:count]] if count else []
        yield point, dict(slot=slot, step=step, full_loss=e["loss"], subnetwork_loss=subloss,
                          full_minus_subnetwork=e["loss"] - subloss if missing else None,
                          **diagnostics(window), **separate)


def targets(curves, q, interval):
    """Reapply the two-consecutive-observation rule using a measured subset."""
    slots = list(curves)
    hits = {}
    for k, curve in curves.items():
        grid = [p for p in curve if p["step"] % interval == 0]
        hits[k] = next((b for a, b in zip(grid, grid[1:]) if max(a["loss"], b["loss"]) <= q), None)
    refs = [k for k in slots[:3] if hits[k]]
    best = min(refs, default=None, key=lambda k: hits[k]["training"])
    chosen = min((k for k in slots[3:9] if hits[k]), default=None,
                 key=lambda k: (hits[k]["training"], hits[k]["flops"], hits[k]["tokens"], k))
    for k, point in hits.items():
        ratio = point["training"] / hits[best]["training"] if point and best else None
        yield dict(interval=interval, slot=k, best_reference=best, complete_references=len(refs) == 3,
                   selected_combined=chosen, attained=bool(point), ratio_vs_available=ratio,
                   **{field: point[field] if point else None for field in TRAINING_POINT})


def reference_loss(curves, primary):
    """Post hoc check of overshoot at the frozen target. Never used for selection.

    Anchor at each DiLoCo qualifying observation, then locate the first actual
    combined observation with equal or better loss. The comparison at this
    reference-specific loss uses one observation on each side.
    """
    for d in primary[:3]:
        for c in primary[3:9]:
            match = None
            if d["attained"]:
                match = next((p for p in curves[c["slot"]] if p["loss"] <= d["loss"]), None)
            yield dict(reference=d["slot"], reference_step=d["step"], reference_loss=d["loss"],
                       reference_training=d["training"], slot=c["slot"],
                       qualifying_loss_difference=(c["loss"] - d["loss"]
                                                   if d["attained"] and c["attained"] else None),
                       first_match_step=match["step"] if match else None,
                       first_match_loss=match["loss"] if match else None,
                       **{key + "_ratio": match[key] / d[key] if match else None
                          for key in ("training", "operands_training", "tokens", "flops")})


def comparisons(curves, rules):
    """Latest affordable actual observation, including step zero if necessary."""
    reference = {p["step"]: p for p in curves[list(curves)[1]]}
    budgets = dict(flops=[reference[2400]["flops"] * f for f in rules["flop_fractions"]],
                   training=[reference[s]["training"] for s in rules["communication_steps"]],
                   tokens=[reference[s]["tokens"] for s in rules["token_steps"]],
                   operands_training=[reference[s]["operands_training"] for s in rules["communication_steps"]])
    for field, limits in budgets.items():
        tol = rules["flop_rounding_relative"] if field == "flops" else 0
        for index, budget in enumerate(limits):
            for slot, points in curves.items():
                p = next(p for p in reversed(points) if p[field] <= budget * (1 + tol))
                require(field != "tokens" or p[field] == budget, f"{slot} missing matched token count")
                yield dict(metric=field, index=index, slot=slot, budget=budget, actual=p[field],
                           difference=p[field] - budget, fraction_used=p[field] / budget,
                           at_cap=p == points[-1], step=p["step"], loss=p["loss"])


def analyze(base, stage):
    matrix = read(base / "protocol/matrix.json")
    protocol = matrix["protocol"]
    rules = protocol["analysis"]
    require(rules.get("communication_basis") == "modeled_training_tensor_bytes"
            and rules["selection_order"] == ["training", "flops", "tokens", "slot"]
            and protocol["evaluation"]["partial_model_rank"] == 0, "unexpected study protocol")
    interval = protocol["evaluation"]["interval"]
    data_hash = read(base / "protocol/data.json")["hash"]
    frozen = read(base / "protocol" / f"{stage}-Q.json")
    slots = [f"{stage}{i}" for i in range(1, 12 if stage == "B" else 10)]
    curves, ends, diag = {}, [], []
    for index, slot in enumerate(slots):
        r = verify_run(base, matrix, slot, data_hash)
        p = matrix["screens"][slot]
        curve = curves[slot] = []
        for point, diagnostic in read_observations(base, slot, r, p, interval):
            curve.append(point)
            diag.append(diagnostic)
        if index < 3:
            method = f"DiLoCo H{p['H']}"
        elif index < 9:
            method = f"Combined {p['coverage']:.0%} H{p['H']}"
        else:
            method = "DDP" if slot == "B10" else "SDP 50%"
        ends.append(dict(slot=slot, method=method, **curve[-1], flops_per_round=p["flops_per_round"],
                         parameters_per_worker=p["P_i"][0]))
    calibration = protocol["calibration"]
    losses = {k: next(p["loss"] for p in curves[k] if p["step"] == calibration["step"]) for k in slots[:3]}
    q = median(losses.values()) + calibration["offset"]
    require(q == frozen["q"] and losses == frozen["losses"] and frozen["reports"] ==
            {k: file_hash(base / "runs" / k / "report.json") for k in slots[:3]},
            "calibration evidence differs from the frozen target")
    hits = [p for period in [interval, *rules.get("sensitivity_intervals", [])]
            for p in targets(curves, q, period)]
    return dict(endpoints=ends, to_q=hits, budgets=list(comparisons(curves, rules)), diagnostics=diag,
                reference_loss=list(reference_loss(curves, hits[:len(slots)])))


def tables(base, data, verify):
    for name, rows in data.items():
        out = base / f"{name}.csv"
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        payload = buf.getvalue().encode()
        if verify:
            require(out.read_bytes() == payload, f"{out} does not reproduce")
        else:
            out.write_bytes(payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=["B", "C"], required=True)
    parser.add_argument("--directory", type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--verify", action="store_true", help="reconcile raw evidence and compare CSVs without writing")
    modes.add_argument("--tables-only", action="store_true", help="refresh only the CSVs")
    args = parser.parse_args()
    base = args.directory.resolve()
    data = analyze(base, args.stage)
    tables(base, data, args.verify)
    if not (args.verify or args.tables_only):
        from .stress_plots import render
        from .stress_summary import markdown
        render(base, args.stage, data)
        (base / "README.md").write_text(markdown(base, args.stage, data))
    first = data["to_q"][0]
    print(f"Verified {len(data['endpoints'])} slots, {sum(e['rounds'] for e in data['endpoints']):,} rounds, "
          f"{len(data['diagnostics'])} monitor observations. Cheapest qualifying DiLoCo {first['best_reference']}, "
          f"complete references {first['complete_references']}, selected combined {first['selected_combined']}.")


if __name__ == "__main__":
    main()

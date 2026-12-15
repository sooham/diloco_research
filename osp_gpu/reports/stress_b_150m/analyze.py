"""Reproduce the Stage B tables from the published CPU-readable logs.

Only the recorded monitor grid is used. No model, network or holdout access.
Run with Python 3.12. To render the four figures also run plots.py.
"""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median

BASE = Path(__file__).resolve().parent
SLOTS = [f"B{i}" for i in range(1, 12)]
REFS = SLOTS[:3]
COMBINED = SLOTS[3:9]


def read(path):
    return json.loads(path.read_text())


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(name, rows):
    with (BASE / name).open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def label(slot, profile):
    if slot in REFS:
        return f"DiLoCo H{profile['H']}"
    if slot in COMBINED:
        return f"Combined {profile['coverage']:.0%} H{profile['H']}"
    return {"B10": "DDP", "B11": "SDP 50%"}[slot]


def observations(report, profile, elapsed, interval=200):
    """Rebuild cumulative costs, optionally omitting some monitoring passes."""
    previous_frames = removed_frames = observed = eval_flops = diag_flops = 0
    for e in report["evaluations"]:
        step = e["step"]
        counters = e["communication"]
        frames = counters["by_category"].get("snapshot_evaluation", 0)
        delta = frames - previous_frames
        previous_frames = frames
        if step % interval:
            removed_frames += delta
            continue
        observed += 1
        final = step == report["steps"]
        actual = report["communication"] if final else counters
        memory = report["resources"] if final else e["resources"]
        rounds = step // profile["H"]
        training = profile["modeled_per_sync"] * rounds
        monitoring = profile["modeled_per_monitor"] * observed
        socket = actual["socket_application_bytes"] - removed_frames
        operands = actual["nccl_training_operand_bytes"]
        monitor_operands = profile["operands_per_monitor"] * observed
        eval_flops += e["estimated_evaluation_flops"]
        diag_flops += e.get("estimated_diagnostic_flops", 0)
        yield dict(step=step, loss=e["loss"], perplexity=e["perplexity"],
                   tokens=step * 65536, rounds=rounds, flops=e["estimated_training_flops"],
                   seconds=elapsed if final else e["elapsed_run_seconds"],
                   peak=max(r["cuda_peak_allocated"] for r in memory.values()),
                   training=training, monitoring=monitoring, socket=socket,
                   total=training + monitoring + socket, evaluation_flops=eval_flops,
                   diagnostic_flops=diag_flops, operands_training=operands,
                   operands_monitor=monitor_operands,
                   operands_plus_socket=operands + monitor_operands + socket)


def load(slot, profile, data_hash):
    folder = BASE / "runs" / slot
    attempt = read(folder / "attempt.json")
    ledger = read(folder / "ledger.json")
    report = read(folder / "report.json")
    config = report["config"]
    check(attempt["status"] == ledger["status"] == report["status"] == "complete"
          and not report["communication_is_lower_bound"]
          and attempt["elapsed"] <= profile["seconds"]
          and attempt["reason"] == "step_cap" and report["steps"] == profile["steps"],
          f"{slot} incomplete")
    check(attempt["report"] == ledger["report_hash"] == sha256(folder / "report.json")
          and attempt["rounds"] == sha256(folder / "rounds.jsonl")
          and report["checkpoint_manifest_hash"] == sha256(folder / "checkpoint-manifest.json")
          and attempt["binding"] == report["binding"] == ledger["binding"]
          and ledger["spec"] == read(folder / "run.json") == read(BASE / "protocol" / f"{slot}.json"),
          f"{slot} artifact mismatch")
    check(config["seed"] == 101 and config["data_hash"] == data_hash
          and all(config[k] == profile[k] for k in ("arm", "coverage", "H", "P", "P_i")),
          f"{slot} config mismatch")
    with (folder / "rounds.jsonl").open() as log:
        steps = [json.loads(line)["step"] for line in log]
    check(steps == list(range(profile["H"], profile["steps"] + 1, profile["H"])),
          f"{slot} round log incomplete")
    evaluations = report["evaluations"]
    check([e["step"] for e in evaluations] == list(range(0, report["steps"] + 1, 200))
          and all(e["split"] == "monitor" and e["target_count"] == 524288
                  and math.isfinite(e["loss"]) for e in evaluations), f"{slot} monitor grid")
    for e in [*evaluations, dict(step=report["steps"], communication=report["communication"])]:
        c = e["communication"]
        hist = c["nccl_size_histogram"]
        train = profile["operands_per_sync"] * (e["step"] // profile["H"])
        monitor = profile["operands_per_monitor"] * (e["step"] // 200 + 1)
        check(c["nccl_training_operand_bytes"] == train
              and c.get("nccl_monitor_operand_bytes", 0) == monitor
              and sum(int(k) * v for k, v in hist.items()) == c["nccl_collective_operand_bytes"] == train + monitor
              and sum(hist.values()) == c["nccl_collective_calls"]
              and sum(c["by_category"].values()) == c["socket_application_bytes"],
              f"{slot} communication mismatch at {e['step']}")
    elapsed = ledger["seconds"] + report["data_verification_seconds"]
    curve = list(observations(report, profile, elapsed))
    with (folder / "monitor.csv").open() as file:
        recorded = [{k: json.loads(v) for k, v in row.items()} for row in csv.DictReader(file)]
    check(curve == recorded, f"{slot} monitor export differs from raw observations")
    with (folder / "telemetry.jsonl").open() as file:
        samples = [json.loads(line) for line in file]
    device_mib = max(float(g.split(",")[-1]) for s in samples for g in s.get("gpus", [])
                     if g.split(",")[-1].strip().isnumeric())
    summary = dict(slot=slot, method=label(slot, profile), **curve[-1],
                   reserved=max(v["cuda_peak_reserved"] for v in report["resources"].values()),
                   device_peak_mib=device_mib, warm_targets_per_second=report["warm_targets_per_second"],
                   allocation_seconds=attempt["elapsed"], flops_per_round=profile["flops_per_round"],
                   parameters_per_worker=profile["P_i"][0], collective_calls=report["communication"]["nccl_collective_calls"])
    return report, curve, summary


def diagnostics(slot, report):
    """Summarize the preceding 200 updates and each contemporaneous monitor pass."""
    with (BASE / "runs" / slot / "rounds.jsonl").open() as log:
        records = iter(map(json.loads, log))
        h = report["config"]["H"]
        for e in report["evaluations"]:
            step = e["step"]
            subnet = e.get("subnetwork_slice_losses")
            subloss = mean(subnet) if subnet else None
            if subnet:
                check(math.isclose(mean(e["full_slice_losses"]), e["loss"], abs_tol=1e-6),
                      f"{slot} unequal monitor slices at {step}")
            window = [next(records)["summary"] for _ in range(200 // h)] if step else []
            blocks = [b for s in window for name, b in s["blocks"].items() if name.startswith("blocks.")]
            cosines = [b["norm_weighted_pair_cosine"] for b in blocks
                       if b["norm_weighted_pair_cosine"] is not None]
            drift = [d for b in blocks for d in b["drift"] if d is not None]
            yield dict(slot=slot, step=step, full_loss=e["loss"], subnetwork_loss=subloss,
                       full_minus_subnetwork=e["loss"] - subloss if subnet else None,
                       train_loss=mean(s["mean_loss"] for s in window) if window else None,
                       lr=window[-1]["lr"] if window else None,
                       clipped_fraction=mean(s["clipped_fraction"] for s in window) if window else None,
                       mean_block_cosine=mean(cosines) if cosines else None,
                       mean_block_drift=mean(drift) if drift else None)


def first_hit(points, q):
    return next((b for a, b in zip(points, points[1:]) if max(a["loss"], b["loss"]) <= q), None)


def targets(curves, q, interval):
    hits = {slot: first_hit(points, q) for slot, points in curves.items()}
    eligible = [k for k in REFS if hits[k]]
    best = min(eligible, key=lambda k: hits[k]["total"], default=None)
    winner = min((k for k in COMBINED if hits[k]),
                 key=lambda k: (hits[k]["total"], hits[k]["flops"], hits[k]["seconds"], k), default=None)
    for slot, point in hits.items():
        fields = point if point else dict.fromkeys(curves[slot][0])
        ratio = point["total"] / hits[best]["total"] if point and best else None
        yield dict(interval=interval, slot=slot, best_reference=best, complete_references=len(eligible) == 3,
                   selected_combined=winner, attained=bool(point), ratio_vs_available=ratio, **fields)


def comparisons(curves, rules):
    reference = {p["step"]: p for p in curves["B2"]}
    budgets = dict(flops=[reference[2400]["flops"] * f for f in rules["flop_fractions"]],
                   tokens=[s * 65536 for s in rules["token_steps"]], rounds=[4, 8, 12])
    for field in ("training", "total", "operands_training", "operands_plus_socket"):
        budgets[field] = [reference[s][field] for s in rules["communication_steps"]]
    for field, limits in budgets.items():
        tol = rules["flop_rounding_relative"] if field == "flops" else 0
        for index, budget in enumerate(limits):
            for slot, points in curves.items():
                p = next((p for p in reversed(points) if p[field] <= budget * (1 + tol)), None)
                actual = p[field] if p else None
                yield dict(metric=field, index=index, slot=slot, budget=budget, actual=actual,
                           difference=actual - budget if p else None, fraction_used=actual / budget if p else None,
                           at_cap=p == points[-1], step=p["step"] if p else None, loss=p["loss"] if p else None)


def main():
    matrix = read(BASE / "protocol/matrix.json")
    rules = matrix["protocol"]["analysis"]
    data_hash = read(BASE / "protocol/data.json")["hash"]
    frozen = read(BASE / "protocol/B-Q.json")
    curves, reports, ends = {}, {}, []
    for slot in SLOTS:
        check(sha256(BASE / "protocol" / f"{slot}.json") == matrix["configs"][slot],
              f"{slot} config differs from the frozen matrix")
        reports[slot], curves[slot], summary = load(slot, matrix["screens"][slot], data_hash)
        ends.append(summary)
    losses = {k: next(p["loss"] for p in curves[k] if p["step"] == 1600) for k in REFS}
    q = median(losses.values()) + 0.02
    check(q == frozen["q"] and losses == frozen["losses"] and
          frozen["reports"] == {k: sha256(BASE / "runs" / k / "report.json") for k in REFS},
          "calibration evidence differs from frozen target")
    hits = list(targets(curves, q, 200))
    for interval in rules["sensitivity_intervals"]:
        reduced = {k: list(observations(reports[k], matrix["screens"][k], curves[k][-1]["seconds"], interval))
                   for k in SLOTS}
        hits.extend(targets(reduced, q, interval))
    save("diagnostics.csv", [x for k in SLOTS for x in diagnostics(k, reports[k])])
    save("endpoints.csv", ends)
    save("to_q.csv", hits)
    save("budgets.csv", list(comparisons(curves, rules)))
    print(f"Verified {len(ends)} slots, {sum(e['rounds'] for e in ends):,} rounds, "
          f"{sum(map(len, curves.values()))} monitor points. Q = {q:.9f}")
    print("Cheapest eligible reference", hits[0]["best_reference"])
    print("Eligible combined choice", hits[0]["selected_combined"])


if __name__ == "__main__":
    main()

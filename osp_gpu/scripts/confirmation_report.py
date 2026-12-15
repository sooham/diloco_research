"""Rebuild Stage D comparisons from exported evidence, without loading models or data.

Run with --stage D for training alone, then --stage D-holdout after the once-only
evaluations. The D path never reads holdout selections, metrics or ledgers.
"""
import argparse
from copy import deepcopy
import csv
from hashlib import sha256
import io
import json
import math
from pathlib import Path
from statistics import mean, median, stdev

from ..metrics import evaluation_flops, training_flops
from ..utils import canonical, file_hash
from .stress_report import read, read_observations, require, verify_optimizer


FIELDS = ("training", "flops", "tokens")
HIT = ("step", "loss", "rounds", *FIELDS, "operands_training")


def digest(obj):
    return sha256(canonical(obj)).hexdigest()


def jobs(base, matrix, selections):
    """Validate the calibration, selected candidates and recorded permutations."""
    p = matrix["protocol"]
    rule = p["analysis"]
    require(p["confirmation_seeds"] == [202, 303, 404]
            and p["evaluation"]["interval"] == 200 and p["evaluation"]["partial_model_rank"] == 0
            and rule["communication_basis"] == "modeled_training_tensor_bytes"
            and rule["selection_order"] == [*FIELDS, "slot"], "unexpected confirmation protocol")
    expected = {}
    for stage in ("B", "C"):
        selected = selections["choices"][stage]
        target = read(base / "protocol" / f"{stage}-Q.json")
        refs = [stage + str(i) for i in range(1, 4)]
        q = median(target["losses"].values()) + p["calibration"]["offset"]
        candidates = selected["candidates"]
        for slot, hit in candidates.items():
            if hit is None:
                continue
            profile = matrix["screens"][slot]
            require(0 < hit["step"] <= profile["steps"] and hit["step"] % p["evaluation"]["interval"] == 0
                    and hit["rounds"] == hit["step"] // profile["H"] and 0 <= hit["loss"] <= q
                    and hit["flops"] == hit["rounds"] * profile["flops_per_round"]
                    and hit["tokens"] == hit["step"] * profile["tokens_per_step"]
                    and hit["training"] == hit["rounds"] * profile["modeled_per_sync"]
                    and hit["operands_training"] == hit["rounds"] * profile["operands_per_sync"],
                    f"{slot} invalid screening costs at Q")
        ranking = [tuple(hit[k] for k in FIELDS) + (slot,) for slot, hit in candidates.items() if hit]
        winner = min(ranking)[-1] if ranking else None
        require(set(target["losses"]) == set(refs) and target["q"] == selected["q"] == q
                and target["reports"] == {k: selected["reports"][k] for k in refs}
                and set(candidates) == {stage + str(i) for i in range(4, 10)}
                and all(selected[k] == rule[k] for k in ("communication_basis", "selection_order"))
                and selected["winner"] == winner, f"{stage} frozen target or winner changed")
        order = []
        if winner:
            for seed in p["confirmation_seeds"]:
                slots = matrix["order"][f"{stage}-{seed}"]
                require(sorted(slots) == [*refs, "selected"], "invalid order")
                names = [f"D-{stage}-{seed}-{winner if s == 'selected' else s}" for s in slots]
                order.extend(names)
                for parent in (*refs, winner):
                    name = f"D-{stage}-{seed}-{parent}"
                    expected[name] = (stage, seed, parent, names.index(name) + 1)
        require(order == selected["order"], f"{stage} permutation changed")
    require(set(expected) == set(selections["configs"]), "confirmation slots changed")
    return expected


def training_endpoint(base, name, parent, seed, matrix, data_hash, config_hash, q):
    path = base / "runs" / name
    f = base / "protocol" / f"{name}.json"
    if not path.exists():
        return None, None
    spec = read(f)
    p = matrix["protocol"]
    profile = matrix["screens"][parent]
    # A confirmation may only change these three fields from its screening arm.
    original = deepcopy(spec)
    original["training"]["seed"] = p["screen_seed"]
    original["run"]["quality_target"] = None
    original["execution"]["checkpoint_layout"] = "weights"
    payload = (json.dumps(original, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    require(sha256(payload).hexdigest() == matrix["configs"][parent] and file_hash(f) == config_hash
            and spec["training"]["seed"] == seed and spec["run"]["quality_target"] == q
            and spec["execution"]["checkpoint_layout"] == "shared", f"{name} changed configuration")
    attempt = read(path / "attempt.json")
    if attempt["status"] != "complete":
        return None, None
    r = read(path / "report.json")
    cfg, steps = r["config"], r["steps"]
    ledger = read(path / "ledger.json")
    checkpoint = read(path / "checkpoint-manifest.json")
    binding = digest(dict(spec=spec, config=cfg))
    require(ledger["status"] == r["status"] == "complete" and len(ledger["sessions"]) == 1
            and not r["communication_is_lower_bound"] and attempt["elapsed"] <= profile["seconds"]
            and ledger["spec"] == read(path / "run.json") == spec and attempt["config"] == config_hash
            and binding == ledger["binding"] == r["binding"] == attempt["binding"]
            and file_hash(path / "report.json") == ledger["report_hash"] == attempt["report"]
            and file_hash(path / "rounds.jsonl") == attempt["rounds"]
            and file_hash(path / "checkpoint-manifest.json") == r["checkpoint_manifest_hash"]
            and r["checkpoint"] == f"checkpoint-{steps}" and checkpoint["config"] == cfg
            and steps == attempt["steps"] == checkpoint["step"] and 0 < steps <= profile["steps"]
            and r["round"] == checkpoint["round"] == steps // profile["H"]
            and set(checkpoint["files"]) == {f"worker-{i}.pt" for i in range(4)},
            f"{name} invalid training provenance or checkpoint")
    verify_optimizer(name, spec["training"], cfg)
    missing = sum(4 * math.prod(cfg["shapes"][k]) for k, group in cfg["holders"].items() if 0 not in group)
    transfer = sum(8 * (len(group)-1) * math.prod(cfg["shapes"][k]) for k, group in cfg["holders"].items())
    require(cfg["data_hash"] == data_hash and cfg["seed"] == seed and cfg["local_updates"]
            and cfg["num_workers"] == 4 and cfg["batch_size"] == p["sequences_per_gpu"]
            and cfg["microbatch_size"] == p["models"][parent[0]]["microbatch"]
            and cfg["evaluation_segments"] == p["evaluation"]["segments"]
            and cfg["block_holders"] == spec["experiment"]["assignment"]["block_holders"]
            and all(cfg[k] == profile[k] for k in ("arm", "H", "P", "P_i", "coverage"))
            and transfer == profile["modeled_per_sync"] and missing == profile["modeled_per_monitor"]
            and cfg.get("monitor_rank") == (0 if missing else None)
            and cfg["nccl_training_operand_bytes_per_round"] == profile["operands_per_sync"]
            and 2 * missing == profile["operands_per_monitor"], f"{name} training profile mismatch")
    actual = dict(profile, tokens=steps * profile["tokens_per_step"], flops=training_flops(cfg, steps))
    points = [point for point, _ in read_observations(base, name, r, actual, p["evaluation"]["interval"])]
    first = next((b for a, b in zip(points, points[1:]) if a["loss"] <= q and b["loss"] <= q), None)
    require(steps == (first["step"] if first else profile["steps"])
            and r["quality_target_attained"] == bool(first)
            and attempt["reason"] == ("attained" if first else "step_cap"),
            f"{name} did not stop at the first qualifying pair or cap")
    return r, dict(points[-1], preceding_loss=points[-2]["loss"])


def holdout(base, name, r, q, selected_hash, matrix):
    """Check one already exported observation at exactly the selected checkpoint."""
    folder = base / "holdout" / name
    path = folder / "attempt"
    if not path.exists():
        return None
    if (path / "attempt.json").exists():
        attempt = read(path / "attempt.json")
        if attempt["status"] != "complete":
            return None
        require(attempt["report"] == file_hash(path / "report.json"), f"{name} holdout attempt changed")
    ledger, result = read(path / "ledger.json"), read(path / "report.json")
    selection = read(folder / "selection.json")
    expected = digest({k: v for k, v in selection.items() if k != "hash"})
    if (folder / "select-attempt.json").exists():
        attempt = read(folder / "select-attempt.json")
        require(attempt["status"] == "complete" and attempt["selection"] == expected,
                f"{name} holdout gate changed")
    cfg = r["config"]
    identity = selection["identity"]
    targets = cfg["evaluation_segments"] * cfg["model"]["block_size"]
    require(selected_hash == selection["hash"] == expected == ledger["binding"]
            and selection == result["selection"] and selection["format"] == 1
            and selection["protocol_sha256"] == matrix["sources"]["STRESS.md"]
            and selection["run"]["max_sessions"] == len(ledger["sessions"]) == 1
            and selection["run"]["seconds"] == matrix["protocol"]["holdout_seconds"]
            and selection["run"]["rss_bytes"] == matrix["protocol"]["rss_bytes"]
            and ledger["spec"] == dict(selection_hash=expected, run=selection["run"])
            and Path(identity["training_run"]).name == name and identity["training_binding"] == r["binding"]
            and identity["training_report_sha256"] == file_hash(base / "runs" / name / "report.json")
            and identity["checkpoint_manifest_sha256"] == r["checkpoint_manifest_hash"]
            and identity["checkpoint"] == r["checkpoint"] and identity["step"] == r["steps"]
            and identity["data_hash"] == cfg["data_hash"] and identity["quality_target"] == q
            and identity["quality_target_attained"] == r["quality_target_attained"]
            and identity["segments"] == cfg["evaluation_segments"], f"{name} invalid holdout selection")
    if (folder / "protocol.txt").exists():
        require(file_hash(folder / "protocol.txt") == selection["protocol_sha256"], "holdout protocol changed")
    metric = result["metrics"]
    require(ledger["status"] == result["status"] == "complete" and result["state_unchanged"]
            and not result["communication_is_lower_bound"]
            and ledger["report_hash"] == file_hash(path / "report.json")
            and metric["split"] == identity["split"] == "holdout" and metric["step"] == r["steps"]
            and metric["target_unit"] == "token" and metric["target_count"] == identity["target_count"] == targets == 524288
            and metric["estimated_evaluation_flops"] == evaluation_flops(cfg, targets)
            and math.isfinite(metric["loss"]) and math.isclose(metric["perplexity"], math.exp(metric["loss"])),
            f"{name} invalid holdout observation")
    return metric


def compare(stage, winner, seeds, ends, held, rules):
    """Independent implementation of stress.analysis.decisions on exported rows."""
    if not winner:
        return dict(status="no eligible combined screen")
    rows = {}
    differences = {f"{stage}{i}": [] for i in (1, 2, 3)}
    for seed in seeds:
        names = [f"D-{stage}-{seed}-{slot}" for slot in (*differences, winner)]
        selected = names[-1]
        hits = {k: {f: ends[k][f] for f in HIT} if ends[k]["status"] == "attained" else None
                for k in names}
        valid = [k for k in names[:3] if hits[k]]
        best = min(valid, key=lambda k: hits[k]["training"], default=None)
        combined = hits[selected]
        ratio = {f: combined[f] / hits[best][f] for f in FIELDS} if combined and best else None
        row = rows[seed] = dict(cheapest=best, eligible=valid, ratios_vs_available=ratio,
                                observations=hits, missing_runs=[k for k in names if ends[k]["status"] == "missing"],
                                capped_misses=[k for k in names if ends[k]["status"] == "step_cap"],
                                missing_holdouts=[k for k in names if k not in held])
        if len(valid) == 3 and combined and not row["missing_holdouts"]:
            for ref, k in zip(differences, names[:3]):
                differences[ref].append(held[selected] - held[k])
            d = names[2]
            row["d200_dominates"] = (held[d] <= held[selected]
                                     and all(hits[d][f] <= combined[f] for f in ("training", "flops", "loss")))
    if any(r["missing_holdouts"] or r["missing_runs"] or len(r["eligible"]) != 3 for r in rows.values()):
        return dict(status="incomplete", seeds=rows)
    if any(r["capped_misses"] for r in rows.values()):
        return dict(status="combined missed target within cap", seeds=rows)
    quality = {}
    for ref, ds in differences.items():
        upper = mean(ds) + rules["t90"] * stdev(ds) / math.sqrt(3)
        quality[ref] = dict(differences=ds, upper=upper, passed=(upper <= rules["max_upper_loss"]
                           and max(ds) <= rules["max_paired_loss"]))
    med = {k: median(row["ratios_vs_available"][k] for row in rows.values()) for k in FIELDS}
    bytes_ok = (med["training"] <= rules["max_median_bytes_ratio"]
                and max(row["ratios_vs_available"]["training"] for row in rows.values()) < 1)
    resource_ok = all(med[f] <= rules[f"max_median_{f}_ratio"] for f in ("flops", "tokens"))
    ok = bytes_ok and resource_ok and all(v["passed"] for v in quality.values())
    savings = ("threshold met" if bytes_ok else
               "no median advantage" if med["training"] >= 1 else "insufficient savings")
    return dict(status="pass" if ok else "screen failed", seeds=rows, medians=med,
                savings=savings, communication_pass=bytes_ok, resources_pass=resource_ok,
                paired_quality=quality, d200_dominates_all_seeds=all(r["d200_dominates"] for r in rows.values()))


def recommendation(statuses):
    if "incomplete" in statuses:
        return "Restrict conclusions to completed comparisons. No generalization claim."
    if statuses == ["pass", "pass"]:
        return "Consider longer and multi-machine evaluation."
    if statuses[0] == "pass":
        return "Investigate scaling limitations."
    if statuses[1] == "pass":
        return "Investigate the architecture-dependent advantage."
    return "Deprioritize this fixed-mask approach for the tested budgets."


def analyze(base, stage):
    protocol = base / "protocol"
    matrix = read(protocol / "matrix.json")
    require(read(protocol / "A.json")["matrix"] == digest(matrix), "matrix differs from Stage A")
    p = matrix["protocol"]
    selections = read(protocol / "selections.json")
    choices = selections["choices"]
    order = jobs(base, matrix, selections)
    data_hash = read(protocol / "data.json")["hash"]
    complete = stage == "D-holdout"
    gates = read(protocol / "holdouts.json") if complete and order else {}
    if complete:
        require(set(gates) == set(order), "holdout selections do not match the frozen training slots")
    ends, held = {}, {}
    ratios, pairs, metrics = [], [], []
    for name, (model, seed, parent, position) in order.items():
        q = choices[model]["q"]
        profile = matrix["screens"][parent]
        report, point = training_endpoint(base, name, parent, seed, matrix, data_hash, selections["configs"][name], q)
        status = "missing" if not report else "attained" if report["quality_target_attained"] else "step_cap"
        common = dict(name=name, scale=profile["scale"], seed=seed, slot=parent)
        fields = {k: point[k] if point else None for k in (*HIT, "perplexity", "preceding_loss")}
        ends[name] = dict(**common, position=position, coverage=profile["coverage"], H=profile["H"],
                          q=q, status=status, step_cap=profile["steps"], **fields)
        if complete:
            observation = holdout(base, name, report, q, gates[name], matrix) if report else None
            if observation:
                held[name] = observation["loss"]
            metrics.append(dict(**common, status=status, step=fields["step"], selection_hash=gates[name],
                                **{k: observation[k] if observation else None for k in
                                   ("loss", "perplexity", "target_count", "estimated_evaluation_flops")}))
    decisions = {}
    for m in ("B", "C"):
        scale = p["models"][m]["scale"]
        winner = choices[m]["winner"]
        seeds = p["confirmation_seeds"]
        result = decisions[m] = compare(m, winner, seeds, ends, held, p["analysis"])
        for seed, row in result.get("seeds", {}).items():
            best = row["cheapest"]
            k = f"D-{m}-{seed}-{winner}"
            both = bool(row["ratios_vs_available"])
            ratios.append(dict(scale=scale, seed=seed, combined=k, reference=best,
                               qualified_references=len(row["eligible"]), status=ends[k]["status"],
                               **{f: ends[k][f] / ends[best][f] if both else None
                                  for f in (*FIELDS, "operands_training")},
                               monitor_gap=ends[k]["loss"] - ends[best]["loss"] if both else None))
        if complete and winner:
            for i in (1, 2, 3):
                ref = f"{m}{i}"
                diffs = {}
                for seed, row in result["seeds"].items():
                    c, d = (f"D-{m}-{seed}-{s}" for s in (winner, ref))
                    if all(row["observations"][k] and k in held for k in (c, d)):
                        diffs[f"seed_{seed}"] = held[c] - held[d]
                    else:
                        diffs[f"seed_{seed}"] = None
                ds = [v for v in diffs.values() if v is not None]
                verdict = result.get("paired_quality", {}).get(ref, {})
                pairs.append(dict(scale=scale, combined=winner, reference=ref, H=matrix["screens"][ref]["H"],
                                  **diffs, n=len(ds), mean=mean(ds) if ds else None,
                                  sd=stdev(ds) if len(ds) > 1 else None, maximum=max(ds, default=None),
                                  upper=verdict.get("upper"), passed=verdict.get("passed")))
    tables = dict(endpoints=list(ends.values()), ratios=ratios)
    if complete:
        tables.update(holdout=metrics, paired=pairs)
        decisions["decision"] = recommendation([decisions[m]["status"] for m in ("B", "C")])
    return dict(stage=stage, choices=choices, protocol=p, decisions=decisions, tables=tables)


def outputs(data):
    for name, rows in data["tables"].items():
        buf = io.StringIO()
        if rows:
            writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        yield f"{name}.csv", buf.getvalue().encode()
    if data["stage"] == "D-holdout":
        yield "decisions.json", (json.dumps(data["decisions"], indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--stage", choices=["D", "D-holdout"], required=True)
    parser.add_argument("--verify", action="store_true", help="compare the raw inputs and tables without writing")
    args = parser.parse_args()
    base = args.directory.resolve()
    data = analyze(base, args.stage)
    for name, payload in outputs(data):
        if args.verify:
            require((base / name).read_bytes() == payload, f"{name} differs from verified evidence")
        else:
            (base / name).write_bytes(payload)
    if not args.verify:
        from .confirmation_plots import render
        from .confirmation_summary import markdown
        render(base, data)
        (base / "README.md").write_text(markdown(base, data))
    ends = data["tables"]["endpoints"]
    print(f"{args.stage} verified {sum(r['status'] != 'missing' for r in ends)}/{len(ends)} training endpoints, "
          f"{sum(r['status'] == 'attained' for r in ends)} attained Q.")
    if args.stage == "D-holdout":
        print(f"Verified {sum(r['loss'] is not None for r in data['tables']['holdout'])} holdouts.",
              data["decisions"]["decision"])


if __name__ == "__main__":
    main()

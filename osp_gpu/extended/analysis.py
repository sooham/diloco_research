"""Stage E comparisons from verified full-model observations, one scale at a time.

All prices are cumulative training costs. Transfer and operands are distinct
integer byte counts. Ratios and savings are fractions. A gap is the candidate
loss minus the reference loss (right minus left for unordered arm pairs).
No missing trajectory, capped miss or unmatched loss is priced as a crossing.
"""
from fractions import Fraction
from itertools import combinations
from math import isfinite
from statistics import median


CALIBRATION = dict(Q1=2000, Q2=4000, Q3=6000, Q4=8000, Q5=9200)
POINT = ("step", "rounds", "loss", "perplexity", "tokens", "flops", "training", "operands_training")
PRICES = dict(training="modeled_per_sync", operands_training="operands_per_sync", flops="flops_per_round")
GRID = range(0, 10001, 400)


def validate(scale, profiles, curves, frozen):
    slots = [f"E-{scale}-{i:02d}" for i in range(1, 13)]
    if scale not in ("150M", "400M") or set(profiles) != set(slots) or not set(curves) <= set(slots):
        raise ValueError("expected twelve planned slots for one model")
    for i, k in enumerate(slots):
        p = profiles[k]
        if (p["H"] != (50, 100, 200, 400)[i % 4] or p["coverage"] != (1, .75, .5)[i // 4]
                or p["steps"] != 10000 or p["tokens_per_step"] != 65536
                or p["flops"] != p["flops_per_round"] * (10000 // p["H"])
                or any(p[v] <= 0 for v in PRICES.values())):
            raise ValueError(f"{k} invalid planned profile")
        if k not in curves:
            continue
        if [v["step"] for v in curves[k]] != list(GRID):
            raise ValueError(f"{k} invalid monitor grid, omit incomplete trajectories")
        for v in curves[k]:
            if (v["rounds"] != v["step"] // p["H"] or v["tokens"] != 65536 * v["step"]
                    or any(v[f] != v["rounds"] * p[price] for f, price in PRICES.items())
                    or not isfinite(v["loss"]) or v["loss"] < 0):
                raise ValueError(f"{k} invalid training costs or loss at step {v['step']}")
    refs = slots[:4]
    if (any(len({profiles[k][f] for k in refs}) != 1 for f in ("modeled_per_sync", "operands_per_sync"))
            or set(frozen["reports"]) != set(refs) or set(frozen["targets"]) != set(CALIBRATION)
            or set(frozen["losses"]) != set(CALIBRATION)):
        raise ValueError("unexpected DiLoCo reference set or prices")
    for target, step in CALIBRATION.items():
        losses = frozen["losses"][target]
        if (set(losses) != set(refs) or not all(isfinite(x) for x in losses.values())
                or frozen["targets"][target] != median(losses.values()) + .02
                or any(curves[k][step // 400]["loss"] != losses[k] for k in refs if k in curves)):
            raise ValueError(f"{target} inconsistent calibration")
    return slots


def point(v):
    return {k: v[k] if v else None for k in POINT}


def cheapest(slots, hits):
    return min((k for k in slots if hits[k]), key=lambda k: (
        hits[k]["training"], hits[k]["flops"], hits[k]["tokens"], k), default=None)


def relative(candidate, ref):
    """Costs use the same reference arm throughout, including the operand check."""
    paired = bool(candidate and ref)
    def ratio(field):
        return candidate[field] / ref[field] if paired else None
    return dict(training_ratio=ratio("training"), savings=1 - ratio("training") if paired else None,
                operands_ratio=ratio("operands_training"), flops_ratio=ratio("flops"), tokens_ratio=ratio("tokens"),
                loss_gap=candidate["loss"] - ref["loss"] if paired else None,
                reference_dominates=(all(ref[k] <= candidate[k] for k in ("training", "flops", "loss"))
                                     if paired else None))


def reference(labels, slot, v):
    return dict(reference=slot, ref_H=labels[slot]["H"] if slot else None,
                **{"ref_" + k: x for k, x in point(v).items()})


def crossings(labels, curves, frozen, rules):
    slots = list(labels)
    refs, candidates = slots[:4], slots[4:]
    costs, pairs = [], []
    for target, step in CALIBRATION.items():
        q = frozen["targets"][target]
        meta = dict(target=target, q=q, calibration_step=step, primary=target == "Q4")
        hits, prior, states = {}, {}, {}
        for k in slots:
            rows = curves.get(k, ())
            prior[k], hits[k] = next(((a, b) for a, b in zip(rows, rows[1:])
                                      if a["loss"] <= q and b["loss"] <= q), (None, None))
            states[k] = "attained" if hits[k] else "unreached" if k in curves else "incomplete"
        best = cheapest(refs, hits)
        selected = cheapest(candidates, hits)
        count = sum(bool(hits[k]) for k in refs)
        for k, v in hits.items():
            row = dict(**labels[k], **meta, status=states[k], attained=bool(v), **point(v),
                       previous_loss=prior[k]["loss"] if v else None, overshoot=q - v["loss"] if v else None)
            ratios = relative(v, hits.get(best))
            ok = None
            if v and best and k in candidates:
                ok = (ratios["training_ratio"] <= rules["max_bytes_ratio"]
                      and ratios["flops_ratio"] <= rules["max_flops_ratio"]
                      and ratios["tokens_ratio"] <= rules["max_tokens_ratio"])
            costs.append(dict(**row, **reference(labels, best, hits.get(best)), **ratios,
                              qualified_references=count, complete_references=count == 4,
                              partial=bool(v and best and count < 4), best_combined=selected,
                              complete_candidates=all(c in curves for c in candidates),
                              best_coverage=cheapest([s for s in slots if labels[s]["coverage"] ==
                                                      labels[k]["coverage"]], hits),
                              within_limits=ok, passed=ok if meta["primary"] and count == 4 else None))
            if k in candidates:
                for d in refs:
                    pairs.append(dict(**row, **reference(labels, d, hits[d]), ref_status=states[d],
                                      **relative(v, hits[d]), cheapest_reference=d == best,
                                      complete_references=count == 4))
    return costs, pairs


def anchors(labels, curves):
    """A single trained observation at least as good as each trained DiLoCo anchor."""
    slots = list(labels)
    for d in slots[:4]:
        for i, step in enumerate(GRID[1:], 1):
            ref = curves[d][i] if d in curves else None
            for k in slots[4:]:
                match = None
                status = "incomplete"
                if ref and k in curves:
                    match = next((r for r in curves[k][1:] if r["loss"] <= ref["loss"]), None)
                    status = "matched" if match else "unmatched"
                yield dict(**labels[k], **reference(labels, d, ref), anchor_step=step, status=status,
                           matched=bool(match), **point(match), **relative(match, ref))


def limits(slots, profiles, rules):
    """Use the full planned matrix, even when some completed logs are missing."""
    for scope, eligible in (("all", slots), ("full_75", slots[:8])):
        ceiling = min(profiles[k]["flops"] for k in eligible)
        for i, fraction in enumerate(rules["flop_fractions"]):
            budget = ceiling * Fraction(str(fraction))
            yield eligible, "flops", scope, i, fraction, None, budget
    for field in ("training", "operands_training"):
        unit = profiles[slots[0]][PRICES[field]]
        for i, rounds in enumerate(rules["communication_rounds"]):
            yield slots, field, "all", i, None, rounds, rounds * unit


def number(x):
    """Keep exact integer budgets and differences when writing CSV."""
    return int(x) if x.denominator == 1 else float(x)


def spend(rows, field, budget, limit):
    """Limit includes any permitted FLOP rounding. Utilization uses the raw budget."""
    chosen = next((r for r in reversed(rows) if r[field] <= limit), None)
    if not chosen:
        return dict(status="incomplete", **point(None), actual=None, difference=None, unused=None,
                    fraction_used=None, at_cap=None, reaches_budget=None, step_zero_only=None)
    actual = chosen[field]
    return dict(status="observed", **point(chosen), actual=actual, difference=number(actual-budget),
                unused=number(max(0, budget-actual)), fraction_used=float(actual/budget),
                at_cap=chosen["step"] == 10000, reaches_budget=rows[-1][field] >= budget,
                step_zero_only=chosen["step"] == 0)


def group_names(r):
    return "all", r["method"], f"{r['coverage']:.0%}"


def budgets(scale, labels, profiles, curves, rules):
    slots = list(labels)
    by_h = {labels[k]["H"]: k for k in slots[:4]}
    details, frontiers = [], []
    for eligible, metric, scope, i, fraction, rounds, budget in limits(slots, profiles, rules):
        tolerance = Fraction(str(rules["flop_rounding_relative"])) if metric == "flops" else 0
        limit = int(budget * (1 + tolerance))
        meta = dict(metric=metric, scope=scope, index=i, fraction=fraction, communication_rounds=rounds,
                    budget=number(budget), limit=limit)
        chosen = {k: spend(curves.get(k, ()), metric, budget, limit) for k in eligible}
        groups = {}
        for k in eligible:
            for group in group_names(labels[k]):
                groups.setdefault(group, []).append(k)
        winners = {}
        for view in ("available", "restricted"):
            for group, members in groups.items():
                available = [k for k in members if k in curves]
                valid = [k for k in available if view == "available" or chosen[k]["reaches_budget"]]
                # The lower loss wins. Exact ties use the same cost order as Q4.
                winner = winners[view, group] = min(valid, default=None, key=lambda k: (
                    chosen[k]["loss"], chosen[k]["training"], chosen[k]["flops"], chosen[k]["tokens"], k))
                r = chosen[winner] if winner else spend((), metric, budget, limit)
                if not winner and available:
                    r["status"] = "no_eligible_run"
                frontiers.append(dict(scale=scale, **meta, group=group, view=view, planned=len(members),
                                      observed=len(available), eligible=len(valid), slot=winner,
                                      H=labels[winner]["H"] if winner else None,
                                      coverage=labels[winner]["coverage"] if winner else None, **r))
        for k, r in chosen.items():
            d = by_h[labels[k]["H"]]
            gap = r["loss"] - chosen[d]["loss"] if k in curves and d in curves else None
            all_arms, method, coverage = group_names(labels[k])
            details.append(dict(**labels[k], **meta, **r, same_h_reference=d, same_h_gap=gap,
                                best_coverage=winners["available", coverage], best_method=winners["available", method],
                                best_available=winners["available", all_arms],
                                restricted_coverage=winners["restricted", coverage],
                                restricted_method=winners["restricted", method],
                                restricted_available=winners["restricted", all_arms]))
    return details, frontiers


def shared_ranges(scale, labels, profiles, curves, rules):
    """Evaluate each staircase wherever either arm changes within the shared range.

    The first shared limit must buy a trained observation on both arms. Named
    communication budgets in that range are also retained, even on flat sections.
    """
    slots = list(labels)
    for field in ("training", "operands_training"):
        unit = profiles[slots[0]][PRICES[field]]
        named = {n * unit: n for n in rules["communication_rounds"]}
        for a, b in combinations(slots, 2):
            left, right = curves.get(a), curves.get(b)
            start = stop = None
            grid = [None]
            if left and right:
                start = max(left[1][field], right[1][field])
                stop = min(left[-1][field], right[-1][field])
                values = set(named).union(r[field] for rows in (left, right) for r in rows)
                grid = sorted(v for v in values if start <= v <= stop)
            for budget in grid:
                row = dict(scale=scale, metric=field, left=a, right=b,
                           status="incomplete" if budget is None else "observed",
                           shared_start=start, shared_end=stop, budget=budget,
                           communication_rounds=named.get(budget))
                for prefix, rows in (("left", left), ("right", right)):
                    r = spend(rows, field, budget, budget) if budget is not None else None
                    for key in ("step", "loss", "actual", "unused", "fraction_used", "at_cap"):
                        row[f"{prefix}_{key}"] = r[key] if r else None
                row["loss_gap"] = row["right_loss"] - row["left_loss"] if budget is not None else None
                yield row


def endpoints(labels, profiles, curves):
    h400 = list(labels)[3]
    ref = curves[h400][-1] if h400 in curves else None
    for k, p in labels.items():
        r = curves[k][-1] if k in curves else None
        plan = profiles[k]
        rounds = plan["steps"] // p["H"]
        yield dict(**p, status="complete" if r else "incomplete", **point(r),
                   planned_training=plan["modeled_per_sync"] * rounds,
                   planned_operands_training=plan["operands_per_sync"] * rounds,
                   planned_flops=plan["flops"], planned_tokens=plan["steps"] * plan["tokens_per_step"],
                   **reference(labels, h400, ref), **relative(r, ref))


def analyze(scale, profiles, curves, frozen, rules):
    """Return deterministic CSV tables using only verified, intact training curves.

    Call separately for each model. An absent trajectory is incomplete. A supplied
    trajectory must span the full 26-point grid. The caller verifies report hashes.
    """
    slots = validate(scale, profiles, curves, frozen)
    labels = {k: dict(scale=scale, slot=k, method="DiLoCo" if i < 4 else "Combined",
                      coverage=profiles[k]["coverage"], H=profiles[k]["H"])
              for i, k in enumerate(slots)}
    to_q, at_q = crossings(labels, curves, frozen, rules)
    details, frontiers = budgets(scale, labels, profiles, curves, rules)
    return dict(curves=[dict(**labels[k], **point(v)) for k in slots for v in curves.get(k, ())],
                endpoints=list(endpoints(labels, profiles, curves)),
                to_q=to_q, at_q=at_q, anchors=list(anchors(labels, curves)),
                budgets=details, frontiers=frontiers,
                pairs=list(shared_ranges(scale, labels, profiles, curves, rules)))

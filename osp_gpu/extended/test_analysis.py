"""In-memory, synthetic Stage E trajectories for CPU-only regression tests."""
from math import exp, log1p, sin
from statistics import median
import unittest

from .analysis import analyze, cheapest


RULES = dict(flop_rounding_relative=1e-5, flop_fractions=[.25, .5, .75, 1],
             communication_rounds=[8, 16, 24, 48, 72, 96],
             max_bytes_ratio=.8, max_flops_ratio=1.1, max_tokens_ratio=1.8)


def calibrate(curves):
    losses = {f"Q{i}": {slot: rows[step // 400]["loss"] for slot, rows in list(curves.items())[:4]}
              for i, step in enumerate((2000, 4000, 6000, 8000, 9200), 1)}
    return dict(losses=losses, targets={k: median(v.values()) + .02 for k, v in losses.items()},
                reports={k: f"{i:064x}" for i, k in enumerate(list(curves)[:4], 1)})


def fixture(scale="150M"):
    """Approximate budgets and invented losses. No model, data or file access."""
    sizes = {"150M": ((151181184, 120554112, 89927040), (69343, 54826, 40309)),
             "400M": ((388929024, 303985152, 219041280), (167786, 130672, 93558))}
    counts, costs = sizes[scale]
    profiles, curves = {}, {}
    for i in range(12):
        group, j = divmod(i, 4)
        k = f"E-{scale}-{i+1:02d}"
        h = (50, 100, 200, 400)[j]
        size = counts[group]
        transfer = 8 * (4 * size - counts[0])
        operands = 16 * size
        flops = h * costs[group] * 10**9 + 32 * size + counts[0]
        n = 10000 // h
        profiles[k] = dict(scale=scale, H=h, coverage=(1., .75, .5)[group],
                           arm=("C" if group else "D") + str(h), steps=10000, rounds=n,
                           modeled_per_sync=transfer, operands_per_sync=operands,
                           tokens_per_step=65536, flops_per_round=flops, tokens=655360000,
                           flops=flops*n, training_bytes=transfer*n, training_operands=operands*n)
        rows = curves[k] = []
        for step in range(0, 10001, 400):
            s = step / 10000
            loss = (10.42 if not step else 6.4 - .82 * log1p(step / 500)
                    + (.045 * group + .09 * group * s + .018 * j) + .009 * sin(i + 33*s))
            rows.append(dict(step=step, rounds=step//h, tokens=65536*step, flops=flops*(step//h),
                             training=transfer*(step//h), operands_training=operands*(step//h),
                             loss=loss, perplexity=exp(loss)))
    return profiles, curves, calibrate(curves), dict(RULES)


def row(rows, **filters):
    result, = [r for r in rows if all(r[k] == v for k, v in filters.items())]
    return result


def reprice(p, rows):
    for r in rows:
        r.update(flops=r["rounds"] * p["flops_per_round"], training=r["rounds"] * p["modeled_per_sync"],
                 operands_training=r["rounds"] * p["operands_per_sync"])
    p.update(flops=rows[-1]["flops"], training_bytes=rows[-1]["training"],
             training_operands=rows[-1]["operands_training"])


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.p, self.c, self.frozen, self.rules = fixture()
        self.ids = list(self.p)

    def tables(self):
        return analyze("150M", self.p, self.c, self.frozen, self.rules)

    def test_full_matrix_and_training_projection(self):
        for scale in ("150M", "400M"):
            profiles, curves, frozen, rules = fixture(scale)
            for v in next(iter(curves.values())):
                v.update(monitoring=10**16, evaluation_tokens=3244, seconds=-800)
            t = analyze(scale, profiles, curves, frozen, rules)
            self.assertEqual(len(t["curves"]), 312)
            self.assertEqual(len(t["endpoints"]), 12)
            self.assertEqual(len(t["to_q"]), 60)
            self.assertEqual(len(t["at_q"]), 160)
            self.assertEqual(len(t["anchors"]), 800)
            self.assertEqual(len(t["budgets"]), 224)
            self.assertEqual(len(t["frontiers"]), 232)
            self.assertEqual(sum(r["rounds"] for r in t["endpoints"]), 1125)
            for rows in t.values():
                self.assertTrue(all(tuple(r) == tuple(rows[0]) for r in rows))
                self.assertFalse(set(rows[0]) & {"monitoring", "evaluation_tokens", "seconds"})
            final = row(t["endpoints"], slot=f"E-{scale}-11")
            self.assertEqual(final["reference"], f"E-{scale}-04")
            self.assertEqual(final["training_ratio"], final["training"] / final["ref_training"])

    def test_crossing_uses_second_consecutive_and_records_actual_gap(self):
        candidate = self.ids[-1]
        q = self.frozen["targets"]["Q4"]
        for v, loss in zip(self.c[candidate][1:], (q, q+.001, q, q-.2)):
            v["loss"] = loss
        t = self.tables()
        hit = row(t["to_q"], slot=candidate, target="Q4")
        self.assertEqual(hit["step"], 1600)
        self.assertEqual(hit["previous_loss"], q)
        self.assertAlmostEqual(hit["overshoot"], .2)
        self.assertEqual(hit["training"], 4 * self.p[candidate]["modeled_per_sync"])
        self.assertTrue(hit["passed"])
        self.assertEqual(hit["best_combined"], candidate)
        self.assertEqual(hit["loss_gap"], hit["loss"] - hit["ref_loss"])
        for d in self.ids[:4]:
            pair = row(t["at_q"], slot=candidate, reference=d, target="Q4")
            self.assertEqual(pair["loss_gap"], hit["loss"] - pair["ref_loss"])
            self.assertEqual(pair["training_ratio"], hit["training"] / pair["ref_training"])
        self.assertIsNone(row(t["to_q"], slot=candidate, target="Q1")["passed"])
        self.rules["max_tokens_ratio"] = .01
        self.assertFalse(row(self.tables()["to_q"], slot=candidate, target="Q4")["passed"])

    def test_no_match_missing_and_partial_are_distinct(self):
        del self.c[self.ids[3]], self.c[self.ids[6]]
        for v in self.c[self.ids[5]]:
            v["loss"] = 99.
        t = self.tables()
        hit = row(t["to_q"], slot=self.ids[4], target="Q4")
        self.assertTrue(hit["partial"])
        self.assertIsNone(hit["passed"])
        self.assertEqual(hit["reference"], self.ids[2])
        self.assertFalse(hit["complete_candidates"])
        for i, status, anchor_status in ((5, "unreached", "unmatched"), (6, "incomplete", "incomplete")):
            miss = row(t["to_q"], slot=self.ids[i], target="Q4")
            self.assertEqual(miss["status"], status)
            self.assertIsNone(miss["training"])
            self.assertIsNone(miss["training_ratio"])
            anchor = row(t["anchors"], slot=self.ids[i], reference=self.ids[0], anchor_step=400)
            self.assertEqual(anchor["status"], anchor_status)
            self.assertIsNone(anchor["step"])
        del self.c[self.ids[0]], self.c[self.ids[1]], self.c[self.ids[2]]
        hit = row(self.tables()["to_q"], slot=self.ids[4], target="Q4")
        self.assertTrue(hit["attained"])
        self.assertIsNone(hit["training_ratio"])
        self.assertIsNone(hit["reference"])

    def test_single_match_can_precede_qualification(self):
        d, c = self.ids[3], self.ids[11]
        anchor = self.c[d][20]
        self.c[c][1]["loss"] = anchor["loss"]
        self.c[c][2]["loss"] = anchor["loss"] + .5
        t = self.tables()
        matched = row(t["anchors"], reference=d, slot=c, anchor_step=8000)
        self.assertTrue(matched["matched"])
        self.assertEqual(matched["step"], 400)
        self.assertEqual(matched["training_ratio"], self.c[c][1]["training"] / anchor["training"])
        self.assertEqual(row(t["to_q"], slot=c, target="Q4")["status"], "unreached")

    def test_ties_are_stable_and_lexicographic(self):
        keys = self.ids[:5]
        hits = {k: dict(training=b, flops=f, tokens=t) for k, (b, f, t) in zip(
            keys, [(1, 1, 2), (1, 1, 2), (1, 1, 3), (1, 2, 1), (2, 0, 0)])}
        for i, k in enumerate(keys):
            self.assertEqual(cheapest(reversed(keys[i:]), hits), k)

    def test_exact_flop_tolerance_and_planned_ranges_even_with_missing_minimum(self):
        # A number above 2**53 detects accidental use of rounded float limits.
        base = 10**17
        allowed = base // 100000
        caps = [base*2]*9 + [base+allowed, base+allowed+50, base]
        for k, cap in zip(self.ids, caps):
            self.p[k]["flops_per_round"] = cap // self.p[k]["rounds"]
            reprice(self.p[k], self.c[k])
        del self.c[self.ids[-1]]
        rows = self.tables()["budgets"]
        filt = dict(metric="flops", scope="all", index=3)
        edge = row(rows, slot=self.ids[9], **filt)
        excess = row(rows, slot=self.ids[10], **filt)
        self.assertEqual(edge["budget"], base)
        self.assertEqual(edge["limit"], base + allowed)
        self.assertEqual(edge["difference"], allowed)
        self.assertEqual(edge["unused"], 0)
        self.assertEqual(edge["step"], 10000)
        self.assertEqual(excess["step"], 9600)
        self.assertEqual(row(rows, slot=self.ids[11], **filt)["status"], "incomplete")
        self.assertEqual(row(rows, metric="flops", scope="full_75", slot=self.ids[0], index=3)["budget"], base*2)
        self.assertFalse(any(r["scope"] == "full_75" and r["coverage"] == .5 for r in rows))

    def test_byte_budget_has_no_rounding_tolerance(self):
        candidate = self.ids[-1]
        limit = self.p[self.ids[0]]["modeled_per_sync"] * 8
        self.p[candidate]["modeled_per_sync"] = limit + 1
        reprice(self.p[candidate], self.c[candidate])
        r = row(self.tables()["budgets"], metric="training", slot=candidate, index=0)
        self.assertTrue(r["step_zero_only"])
        self.assertTrue(r["reaches_budget"])
        self.assertEqual(r["unused"], limit)
        self.assertEqual(r["actual"], 0)
        self.assertEqual(r["step"], 0)

    def test_available_vs_restricted_operand_and_transfer(self):
        candidate = self.ids[-1]
        for v in self.c[candidate][1:]:
            v["loss"] = .1
        t = self.tables()
        for field, key in (("training", "modeled_per_sync"), ("operands_training", "operands_per_sync")):
            hit = row(t["budgets"], slot=candidate, metric=field, index=5)
            self.assertEqual(hit["budget"], self.p[self.ids[0]][key] * 96)
            self.assertTrue(hit["at_cap"])
            self.assertFalse(hit["reaches_budget"])
            self.assertEqual(hit["best_available"], candidate)
            self.assertNotEqual(hit["restricted_available"], candidate)
            self.assertEqual(hit["unused"], hit["budget"] - hit["actual"])
            self.assertEqual(hit["fraction_used"], hit["actual"] / hit["budget"])
            restricted = row(t["frontiers"], metric=field, group="all", view="restricted", index=5)
            self.assertEqual(restricted["slot"], hit["restricted_available"])
            self.assertTrue(restricted["reaches_budget"])
        f = row(t["budgets"], slot=candidate, metric="flops", scope="all", index=0)
        ref = row(t["budgets"], slot=self.ids[3], metric="flops", scope="all", index=0)
        self.assertEqual(f["same_h_gap"], f["loss"] - ref["loss"])

    def test_pairwise_grid_uses_shared_actual_spending_only(self):
        d, c = self.ids[3], self.ids[10]
        t = self.tables()
        for field in ("training", "operands_training"):
            rows = [r for r in t["pairs"] if r["metric"] == field and (r["left"], r["right"]) == (d, c)]
            self.assertEqual(rows[0]["budget"], max(self.c[k][1][field] for k in (d, c)))
            self.assertEqual(rows[-1]["budget"], min(self.c[k][-1][field] for k in (d, c)))
            self.assertEqual([r["budget"] for r in rows], sorted({r["budget"] for r in rows}))
            self.assertTrue(any(r["communication_rounds"] == 8 for r in rows))
            for r in rows:
                for prefix, key in (("left", d), ("right", c)):
                    point = [p for p in self.c[key] if p[field] <= r["budget"]][-1]
                    self.assertEqual(point["step"], r[prefix + "_step"])
                    self.assertEqual(point["loss"], r[prefix + "_loss"])
                self.assertEqual(r["loss_gap"], r["right_loss"] - r["left_loss"])

    def test_invalid_counter_grid_and_calibration(self):
        self.c[self.ids[3]][2]["training"] += 1
        with self.assertRaisesRegex(ValueError, "training costs"):
            self.tables()
        self.c[self.ids[3]][2]["training"] -= 1
        self.c[self.ids[7]].pop()
        with self.assertRaisesRegex(ValueError, "monitor grid"):
            self.tables()
        del self.c[self.ids[7]]
        self.frozen["targets"]["Q4"] += .01
        with self.assertRaisesRegex(ValueError, "calibration"):
            self.tables()


if __name__ == "__main__":
    unittest.main()

"""CPU-only regression tests for the published screening comparisons."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .stress_report import (comparisons, reconcile_counters, reference_loss, tables, targets,
                            verify_optimizer, verify_round_rates)


def fixture(stage):
    # The final two low losses are consecutive. The isolated low loss is ineligible.
    curves = {}
    for arm in range(1, 12 if stage == "B" else 10):
        transfer = (60, 40, 20, 55, 35, 18, 50, 25, 15, 1, 1)[arm - 1]
        curves[f"{stage}{arm}"] = [
            dict(step=200*i, rounds=i, loss=loss, perplexity=2, tokens=i*65536*200,
                 flops=i*100_000, training=i*transfer, operands_training=i*transfer*2)
            for i, loss in enumerate([9, 3, 6, 5, 4] + [3]*8)
        ]
    return curves


class ReportTests(unittest.TestCase):
    def test_shared_optimizer_settings(self):
        config = dict(lr=.0004, compute_schedule=None, grad_clip_norm=1.,
                      lr_schedule=dict(type="constant", warmup_steps=1000),
                      optimizer=dict(type="adamw", betas=[.9, .95]))
        verify_optimizer("B1", config, config)
        for changes in (dict(compute_schedule={"per_step": 1, "budget": 88000}),
                        dict(lr=.004), dict(grad_clip_norm=.5),
                        dict(lr_schedule=dict(type="cosine", warmup_steps=1000)),
                        dict(lr_schedule=dict(type="constant", warmup_steps=999)),
                        dict(optimizer=dict(type="adamw", betas=[.9, .999]))):
            invalid = config | changes
            with self.subTest(changes=changes):
                with self.assertRaisesRegex(ValueError, "optimizer"):
                    verify_optimizer("C6", invalid, invalid)
                with self.assertRaisesRegex(ValueError, "optimizer"):
                    verify_optimizer("C6", invalid, config)

    def test_every_round_learning_rate(self):
        rows = [dict(step=step, summary=dict(lr=lr)) for step, lr in
                [(1, 4e-7), (50, 2e-5), (999, .0003996), (1000, .0004),
                 (1001, .0004), (2400, .0004), (4400, .0004)]]
        verify_round_rates("B11", rows)
        # The first corruption is between monitor observations, the second after warmup.
        for index in (1, 4):
            invalid = [r.copy() for r in rows]
            invalid[index]["summary"] = dict(lr=rows[index]["summary"]["lr"] * .999999)
            with self.assertRaisesRegex(ValueError, f"step {rows[index]['step']}"):
                verify_round_rates("C9", invalid)

    def test_selection_ignores_nontraining_and_controls(self):
        for stage in "BC":
            curves = fixture(stage)
            for point in curves[f"{stage}9"]:
                point.update(total=10**9, seconds=10**9, monitoring=10**9, evaluation_tokens=10**9)
            rows = list(targets(curves, 4, 200))
            winner = rows[8]
            self.assertEqual((winner["step"], winner["training"]), (1000, 75))
            self.assertEqual(winner["best_reference"], f"{stage}3")
            self.assertEqual(winner["selected_combined"], f"{stage}9")
            self.assertAlmostEqual(winner["ratio_vs_available"], .75)
            self.assertTrue(winner["complete_references"])
            self.assertFalse({"total", "seconds", "monitoring", "evaluation_tokens"} & winner.keys())
            self.assertEqual(next(targets(curves, 4, 400))["step"], 1200)

    def test_missing_reference_and_absent_combined(self):
        curves = fixture("B")
        for k in ("B3", "B4", "B5", "B6", "B7", "B8", "B9"):
            curves[k] = curves[k][:5]
        rows = list(targets(curves, 4, 200))
        self.assertFalse(rows[0]["complete_references"])
        self.assertEqual(rows[0]["best_reference"], "B2")
        self.assertFalse(rows[2]["attained"])
        self.assertIsNone(rows[2]["ratio_vs_available"])
        self.assertIsNone(rows[0]["selected_combined"])

    def test_reference_loss_uses_first_actual_match_and_preserves_misses(self):
        curves = fixture("B")
        for point in curves["B9"]:
            point["loss"] = 3.1 if point["step"] < 1800 else 2.9
        for point in curves["B6"]:
            point["loss"] = 3.2
        primary = list(targets(curves, 4, 200))
        checks = list(reference_loss(curves, primary))
        self.assertEqual(len(checks), 18)
        self.assertEqual(checks[-1]["reference"], "B3")
        self.assertEqual(checks[-1]["reference_step"], 1000)
        self.assertEqual(checks[-1]["first_match_step"], 1800)
        self.assertAlmostEqual(checks[-1]["training_ratio"], 9*15 / (5*20))
        self.assertAlmostEqual(checks[-1]["qualifying_loss_difference"], .1)
        self.assertIsNone(checks[-4]["training_ratio"])
        self.assertIsNone(checks[-4]["first_match_step"])

    def test_budget_grid_rounding_and_step_zero(self):
        curves = fixture("B")
        for row in curves["B6"]:
            if row["step"] > 0:
                row["flops"] += 1
                row["training"] = 10**9
        rules = dict(flop_fractions=[.5], token_steps=[1200], communication_steps=[1200],
                     flop_rounding_relative=.00001)
        groups = {p["metric"]: p for p in comparisons(curves, rules) if p["slot"] == "B6"}
        self.assertEqual(set(groups), {"flops", "tokens", "training", "operands_training"})
        self.assertEqual(groups["flops"]["step"], 1200)
        self.assertEqual(groups["flops"]["difference"], 1)
        self.assertEqual(groups["tokens"]["difference"], 0)
        self.assertEqual(groups["training"]["step"], 0)
        self.assertEqual(groups["training"]["loss"], 9)

    def test_reconstruction_operands_and_payload(self):
        counters = dict(nccl_training_operand_bytes=40, nccl_monitor_send_bytes=21,
                        nccl_monitor_receive_bytes=21, nccl_monitor_operand_bytes=42,
                        nccl_monitor_calls=6, nccl_collective_operand_bytes=82,
                        nccl_collective_calls=8, nccl_size_histogram={"7": 6, "20": 2},
                        socket_application_bytes=3, by_category={"training_control": 3})
        profile = dict(operands_per_sync=20, modeled_per_monitor=7)
        reconcile_counters(counters, profile, 2, 3, 1, "fixture")
        for counter in ("nccl_monitor_send_bytes", "nccl_monitor_receive_bytes", "nccl_monitor_calls",
                        "nccl_training_operand_bytes", "nccl_monitor_operand_bytes"):
            with self.assertRaisesRegex(ValueError, "do not reconcile"):
                reconcile_counters({**counters, counter: 0}, profile, 2, 3, 1, "fixture")

    def test_verification_is_read_only(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            data = {"to_q": list(targets(fixture("B"), 4, 200))}
            tables(root, data, verify=False)
            tables(root, data, verify=True)
            path = root / "to_q.csv"
            path.write_text("stale")
            with self.assertRaisesRegex(ValueError, "does not reproduce"):
                tables(root, data, verify=True)
            self.assertEqual(path.read_text(), "stale")


if __name__ == "__main__":
    unittest.main()

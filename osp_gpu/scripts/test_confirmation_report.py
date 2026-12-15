"""CPU-only tests. All training and held-out observations are synthetic."""
import json
import math
from pathlib import Path
import unittest
from unittest.mock import patch

from .confirmation_report import compare, digest, holdout, jobs, outputs, recommendation


SEEDS = [202, 303, 404]
RULES = dict(max_median_bytes_ratio=.80, max_median_flops_ratio=1.1, max_median_tokens_ratio=1.8,
             t90=1.8856, max_upper_loss=.02, max_paired_loss=.04,
             communication_basis="modeled_training_tensor_bytes", selection_order=["training", "flops", "tokens", "slot"])


class DecisionTests(unittest.TestCase):
    def setUp(self):
        self.ends, self.held = {}, {}
        for seed in SEEDS:
            for arm, cost in zip((1, 2, 3, 9), (400, 200, 100, 80)):
                k = f"D-B-{seed}-B{arm}"
                self.ends[k] = dict(status="attained", training=cost, flops=110 if arm == 9 else 100,
                                    tokens=180 if arm == 9 else 100, rounds=10, step=2000, loss=4.,
                                    operands_training=110 if arm == 9 else 100, monitoring=10**12)
                self.held[k] = 4.01 if arm == 9 else 4.

    def decision(self):
        return compare("B", "B9", SEEDS, self.ends, self.held, RULES)

    def test_inclusive_limits_and_training_only(self):
        result = self.decision()
        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["medians"], dict(training=.8, flops=1.1, tokens=1.8))
        self.assertEqual(result["seeds"][202]["cheapest"], "D-B-202-B3")
        self.assertNotIn("monitoring", result["seeds"][202]["observations"]["D-B-202-B9"])
        self.assertFalse(result["d200_dominates_all_seeds"])

    def test_one_seed_tie_breaks_communication_rule(self):
        self.ends["D-B-404-B9"]["training"] = 100
        self.assertEqual(self.decision()["status"], "screen failed")
        self.assertFalse(self.decision()["communication_pass"])
        for seed in SEEDS:
            self.ends[f"D-B-{seed}-B9"]["training"] = 101
        self.assertTrue(self.decision()["d200_dominates_all_seeds"])
        self.assertEqual(self.decision()["savings"], "no median advantage")

    def test_median_of_paired_ratios_and_different_references(self):
        self.ends["D-B-404-B2"].update(training=90, flops=90)
        self.ends["D-B-303-B1"].update(training=95, flops=95)
        d = self.decision()
        self.assertEqual(d["seeds"][404]["cheapest"], "D-B-404-B2")
        self.assertEqual(d["medians"]["training"], 80 / 95)
        self.assertFalse(d["resources_pass"])

    def test_wide_paired_interval(self):
        for seed, gap in zip(SEEDS, (-.019, .01, .039)):
            self.held[f"D-B-{seed}-B9"] = 3.0 + gap
            self.held[f"D-B-{seed}-B1"] = 3.
        d = self.decision()
        q = d["paired_quality"]
        self.assertAlmostEqual(q["B1"]["upper"], .01 + 1.8856*.029/math.sqrt(3))
        self.assertLess(max(q["B1"]["differences"]), .04)
        self.assertFalse(q["B1"]["passed"])
        self.assertTrue(q["B2"]["passed"])
        self.assertEqual(d["status"], "screen failed")

    def test_missing_reference_never_uses_available_ratio_as_pass(self):
        self.ends["D-B-202-B3"]["status"] = "step_cap"
        d = self.decision()
        self.assertEqual(d["status"], "incomplete")
        self.assertEqual(d["seeds"][202]["ratios_vs_available"]["training"], .4)
        self.assertNotIn("medians", d)
        self.assertNotIn("paired_quality", d)

    def test_cap_missing_holdout_and_missing_run_are_distinct(self):
        name = "D-B-202-B9"
        self.ends[name]["status"] = "step_cap"
        self.assertEqual(self.decision()["status"], "combined missed target within cap")
        del self.held[name]
        d = self.decision()
        self.assertEqual(d["status"], "incomplete")
        self.assertEqual(d["seeds"][202]["missing_holdouts"], [name])
        self.ends[name]["status"] = "missing"
        d = self.decision()
        self.assertEqual(d["seeds"][202]["capped_misses"], [])
        self.assertEqual(d["seeds"][202]["missing_runs"], [name])
        self.assertIn("Restrict", recommendation(["pass", d["status"]]))

    def test_training_outputs_have_no_holdout(self):
        data = dict(stage="D", tables=dict(endpoints=[dict(seed=202)], ratios=[]))
        self.assertEqual(set(dict(outputs(data))), {"endpoints.csv", "ratios.csv"})
        data.update(stage="D-holdout", decisions=dict(B=self.decision()))
        self.assertEqual(json.loads(dict(outputs(data))["decisions.json"])["B"]["status"], "pass")


class GateTests(unittest.TestCase):
    def test_selection_tiebreak_and_permutation(self):
        source = Path("/in-memory")
        frozen = dict(q=4., losses={}, reports={})
        p = dict(analysis=RULES, confirmation_seeds=SEEDS, calibration=dict(offset=.02),
                 evaluation=dict(interval=200, partial_model_rank=0))
        m = dict(protocol=p, screens={}, order={})
        selections = dict(choices={}, configs={})
        def target(path):
            stage = path.name[0]
            return dict(frozen, losses={f"{stage}{i}": 3.98 for i in range(1, 4)},
                        reports={f"{stage}{i}": str(i) for i in range(1, 4)})
        for model in "BC":
            keys = [f"{model}{i}" for i in range(1, 10)]
            pick = selections["choices"][model] = dict(q=4., candidates=dict.fromkeys(keys[3:]), winner=keys[5],
                      reports=target(Path(model))["reports"], order=[], communication_basis=RULES["communication_basis"],
                      selection_order=RULES["selection_order"])
            for i in (4, 6):
                slot = f"{model}{i}"
                m["screens"][slot] = dict(H=200, steps=2000, tokens_per_step=2, modeled_per_sync=100,
                                          operands_per_sync=50, flops_per_round=20-i)
                pick["candidates"][slot] = dict(step=400, rounds=2, loss=3.9, training=200, tokens=800,
                                                flops=2*(20-i), operands_training=100)
            for seed in SEEDS:
                m["order"][f"{model}-{seed}"] = ["selected", *keys[:3]]
                for slot in (keys[5], *keys[:3]):
                    name = f"D-{model}-{seed}-{slot}"
                    pick["order"].append(name)
                    selections["configs"][name] = "hash"
        with patch("osp_gpu.scripts.confirmation_report.read", side_effect=target):
            result = jobs(source, m, selections)
            self.assertEqual(len(result), 24)
            self.assertEqual(result["D-B-202-B6"][-1], 1)
            pick["winner"] = "C4"
            with self.assertRaisesRegex(ValueError, "winner"):
                jobs(source, m, selections)
            pick["winner"] = "C6"
            pick["order"].reverse()
            with self.assertRaisesRegex(ValueError, "permutation"):
                jobs(source, m, selections)

    def test_holdout_must_be_bound_to_training_checkpoint(self):
        base, name = Path("/in-memory"), "D-B-202-B9"
        cfg = dict(data_hash="data", evaluation_segments=512, model=dict(block_size=1024))
        r = dict(config=cfg, quality_target_attained=True, binding="train", checkpoint="checkpoint-2000",
                 checkpoint_manifest_hash="manifest", steps=2000)
        run = dict(seconds=240, rss_bytes=1000, max_sessions=1)
        selection = dict(format=1, run=run, protocol_sha256="protocol", identity=dict(
            training_run=str(base/name), training_binding="train", training_report_sha256="hash",
            checkpoint="checkpoint-2000", checkpoint_manifest_sha256="manifest", step=2000,
            data_hash="data", quality_target=4., quality_target_attained=True,
            segments=512, target_count=524288, split="holdout"))
        gate = selection["hash"] = digest(selection)
        ledger = dict(sessions=[{}], spec=dict(selection_hash=gate, run=run), status="complete",
                      report_hash="hash", binding=gate)
        report = dict(selection=selection, status="complete", state_unchanged=True, communication_is_lower_bound=False,
                      metrics=dict(split="holdout", step=2000, target_unit="token", target_count=524288,
                                   estimated_evaluation_flops=777, loss=4., perplexity=math.exp(4.)))
        mem = {"ledger.json": ledger, "report.json": report, "selection.json": selection}
        matrix = dict(sources={"STRESS.md": "protocol"}, protocol=dict(holdout_seconds=240, rss_bytes=1000))
        module = "osp_gpu.scripts.confirmation_report."
        with (patch.object(Path, "exists", lambda path: path.name == "attempt"),
              patch(module + "read", lambda path: mem[path.name]),
              patch(module + "file_hash", return_value="hash"),
              patch(module + "evaluation_flops", return_value=777)):
            self.assertEqual(holdout(base, name, r, 4., gate, matrix)["loss"], 4.)
            r["checkpoint_manifest_hash"] = "different"
            with self.assertRaisesRegex(ValueError, "selection"):
                holdout(base, name, r, 4., gate, matrix)
            r["checkpoint_manifest_hash"] = "manifest"
            report["state_unchanged"] = False
            with self.assertRaisesRegex(ValueError, "observation"):
                holdout(base, name, r, 4., gate, matrix)


if __name__ == "__main__":
    unittest.main()

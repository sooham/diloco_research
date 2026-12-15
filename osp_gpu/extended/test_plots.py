"""CPU-only Stage E plot checks using invented monitor curves."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from . import plots
from .analysis import analyze
from .test_analysis import fixture


def text_in(fig):
    return [label.get_text() for ax in fig.axes for label in ax.texts]


@unittest.skipUnless(find_spec("matplotlib"), "plot environment required")
class PlotTests(unittest.TestCase):
    def test_render_all_training_views(self):
        inputs = fixture()
        tables = analyze("150M", *inputs)
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            gallery = plots.render(base, "150M", *inputs, tables)
            expected = ["transfer", "costs", "gaps", "matched", "compute",
                        "flops", "communication", "operands"]
            self.assertEqual([name for _, name in gallery], [f"{stem}.png" for stem in expected])
            for title, name in gallery:
                self.assertTrue(title)
                with (base / "plots" / name).open("rb") as image:
                    self.assertEqual(image.read(8), b"\x89PNG\r\n\x1a\n")
            self.assertEqual(len(list((base / "plots").iterdir())), len(gallery))

    def test_missing_arms_partial_crossings_and_unmatched_losses(self):
        p, c, f, rules = fixture("400M")
        del c["E-400M-01"], c["E-400M-08"]
        t = analyze("400M", p, c, f, rules)
        costs = text_in(plots._crossings("400M", p, f["targets"], t["to_q"]))
        self.assertIn("incomplete", costs)
        self.assertIn("×", costs)
        self.assertEqual(sum("partial" in v for v in costs), 5)
        anchors = plots._anchors("400M", t["anchors"], rules["max_bytes_ratio"])
        self.assertIn("Missing DiLoCo trajectory", text_in(anchors))
        for marker, state in (("x", "unmatched"), ("_", "incomplete")):
            count = sum(len(line.get_xdata()) for ax in anchors.axes
                        for line in ax.lines if line.get_marker() == marker)
            self.assertGreater(count, 0)
            self.assertEqual(count, sum(r["status"] == state for r in t["anchors"]))
        # Omitting the first reference must not crop later, costlier trajectories.
        compute = plots._trajectories("400M", p, c, f["targets"]["Q4"], "flops")
        for ax in compute.axes:
            self.assertGreater(ax.get_xlim()[1], max(v[-1]["flops"] for v in c.values())/1e15)

    def test_budget_views_distinguish_ties_cap_and_step_zero(self):
        p, c, f, rules = fixture()
        rules["communication_rounds"] = [1, 96]
        t = analyze("150M", p, c, f, rules)
        fig = plots._communication("150M", p, t["budgets"], "training")
        labels = text_in(fig)
        self.assertIn("step zero", labels)
        self.assertTrue(any("cap" in s for s in labels))
        self.assertIn("●", labels)
        a, b, d = list(p)[:3]
        rows = {a: {"loss": 4.0}, b: {"loss": 4.0, "best_method": a},
                d: {"loss": 4.00001, "best_method": a}}
        self.assertTrue(plots._winner(rows[b], rows, "best_method"))
        self.assertFalse(plots._winner(rows[d], rows, "best_method"))

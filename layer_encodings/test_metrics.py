"""Metric arithmetic, evaluation isolation and history snapshot checks."""

import json
from pathlib import Path
import tempfile
import unittest

import torch

from .config import Config
from .data import Images
from .metrics import append_record, new_history, read_checkpoint_history, throughput, write_json
from .model import ResNet18
from .train import evaluate


class MetricsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_throughput_units(self):
        rates = throughput(1024, 2, 128, 4e12, 2.0)
        self.assertEqual(rates["examples_per_second"], 512)
        self.assertEqual(rates["global_batches_per_second"], 1)
        self.assertEqual(rates["forward_passes_per_second"], 64)
        self.assertEqual(rates["estimated_training_tflops_per_second"], 2)
        for invalid in (0, -1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                throughput(1, 1, 1, 1, invalid)

    def test_atomic_json_rejects_nonfinite_values_without_replacing_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "metrics.json"
            write_json(path, {"train": [1, 2]}, compact=True)
            with self.assertRaises(ValueError):
                write_json(path, {"loss": float("nan")})
            self.assertEqual(json.loads(path.read_text()), {"train": [1, 2]})

    def test_history_rejects_duplicate_and_future_observations(self):
        contract = {"seed": 3}
        history = new_history(contract)
        append_record(history, "train", {"step": 3})
        append_record(history, "test", {"step": 2})
        with self.assertRaises(ValueError):
            append_record(history, "test", {"step": 2})
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "metrics.json"
            write_json(path, history)
            self.assertEqual(read_checkpoint_history(path, contract, 3)["test"], [{"step": 2}])
            append_record(history, "test", {"step": 4})
            write_json(path, history)
            with self.assertRaisesRegex(ValueError, "future"):
                read_checkpoint_history(path, contract, 3)

    def test_evaluation_weights_short_last_batch_and_preserves_rng(self):
        config = Config(width=8)
        model = ResNet18(8)
        model.eval()
        dataset = Images("synthetic", "unused", False, seed=7, synthetic_size=5)
        x, y = dataset.batch(range(5))
        with torch.no_grad():
            expected = float(torch.nn.functional.cross_entropy(model(x), y))
        rng = torch.get_rng_state().clone()
        result = evaluate(model.state_dict(), config, dataset, 2, "cpu")
        self.assertAlmostEqual(result["loss"], expected, places=5)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        self.assertEqual(result["examples"], 5)
        self.assertEqual(result["forward_passes"], 3)
        self.assertGreater(result["test_forward_loop_seconds"], 0)


if __name__ == "__main__":
    unittest.main()

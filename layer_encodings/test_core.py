"""Small, mathematical checks; these do not train or download CIFAR-100."""

from dataclasses import replace
import unittest
from unittest.mock import patch

import torch
from torch import nn

from .config import Config, learning_rate, training_steps
from .data import Batches, Images
from .masks import balanced_mask, make_plan
from .model import ResNet18, initial_state, make_worker
from .sync import Synchronizer


class CoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(7)

    def build(self, method, active=4, workers=2):
        config = Config(method=method, active=active, workers=workers, width=16, batch_per_worker=2)
        plan = make_plan(config)
        state = initial_state(config)
        pairs = [make_worker(config, plan, rank, state) for rank in range(workers)]
        models, encodings = [p[0] for p in pairs], [p[1] for p in pairs]
        sync = Synchronizer(config, plan, {k: v.shape for k, v in state.items()}, models, encodings)
        return config, state, models, encodings, sync

    def test_balancing_and_fixed_reproducibility(self):
        for n, m, p in [(8, 8, p) for p in range(3, 9)] + [(3, 8, 3), (8, 32, 12)]:
            for seed in range(5):
                mask = balanced_mask(n, m, p, seed)
                self.assertTrue(torch.all(mask.sum(1) == p))
                self.assertGreater(int(mask.sum(0).min()), 0)
                self.assertLessEqual(int(mask.sum(0).max() - mask.sum(0).min()), 1)
                self.assertTrue(torch.equal(mask, balanced_mask(n, m, p, seed)))

    def test_architecture_and_projection_paths(self):
        model = ResNet18()
        self.assertEqual(len(model.blocks), 8)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 11_220_132)
        self.assertFalse(any(isinstance(m, nn.BatchNorm2d) for m in model.modules()))
        self.assertTrue(all(m.num_groups == 2 for m in model.modules() if isinstance(m, nn.GroupNorm)))
        for mask in ([False] * 8, [False, True] * 4, [True, False] * 4):
            compact = ResNet18(width=8, enabled=mask)
            self.assertEqual(compact(torch.randn(2, 3, 32, 32)).shape, (2, 100))

    def test_assembled_union_matches_common_initialization(self):
        for method in ("b-sdp", "n-sdp", "bb-sdp"):
            _, state, _, _, sync = self.build(method)
            for name, value in sync.assembled_state().items():
                torch.testing.assert_close(value, state[name], rtol=0, atol=0)

    def test_owner_averaging_with_nonuniform_coordinate_coverage(self):
        for method in ("b-sdp", "n-sdp", "bb-sdp"):
            _, state, models, encodings, sync = self.build(method, active=5, workers=3)
            expected = {name: torch.zeros_like(value) for name, value in state.items()}
            for rank, (model, mapping) in enumerate(zip(models, encodings)):
                for name, parameter in model.named_parameters():
                    if parameter.requires_grad:
                        parameter.grad = torch.full_like(parameter, rank + 1.0)
                        mapping[name].add(expected[name], parameter.grad)
            sync.gradients()
            for model, mapping in zip(models, encodings):
                for name, parameter in model.named_parameters():
                    if parameter.requires_grad:
                        truth = mapping[name].take(expected[name] / sync.divisors[name])
                        torch.testing.assert_close(parameter.grad, truth, rtol=0, atol=0)

    def test_full_coverage_matches_global_minibatch_gradient(self):
        x, y = torch.randn(4, 3, 32, 32), torch.tensor([1, 5, 3, 9])
        for method in ("ddp", "b-sdp", "n-sdp", "bb-sdp"):
            config, state, models, _, sync = self.build(method, active=8)
            reference = ResNet18(config.width)
            reference.load_state_dict(state)
            nn.functional.cross_entropy(reference(x), y).backward()
            for rank, model in enumerate(models):
                nn.functional.cross_entropy(model(x[rank * 2:(rank + 1) * 2]), y[rank * 2:(rank + 1) * 2]).backward()
            sync.gradients()
            for model in models:
                for (name, parameter), (ref_name, ref_parameter) in zip(model.named_parameters(), reference.named_parameters()):
                    self.assertEqual(name, ref_name)
                    torch.testing.assert_close(parameter.grad, ref_parameter.grad, rtol=3e-4, atol=2e-6)

    def test_backward_mask_keeps_earlier_input_jacobians(self):
        config, state, models, _, _ = self.build("bb-sdp")
        reference = ResNet18(config.width)
        reference.load_state_dict(state)
        x, y = torch.randn(2, 3, 32, 32), torch.tensor([2, 3])
        nn.functional.cross_entropy(reference(x), y).backward()
        reference_parameters = dict(reference.named_parameters())
        for model in models:
            torch.testing.assert_close(model(x), reference(x), rtol=0, atol=0)
            nn.functional.cross_entropy(model(x), y).backward()
            for name, parameter in model.named_parameters():
                if parameter.requires_grad:
                    torch.testing.assert_close(parameter.grad, reference_parameters[name].grad, rtol=0, atol=0)
                else:
                    self.assertIsNone(parameter.grad)

    def test_sparse_models_remove_storage_and_refresh_frozen_weights(self):
        for method in ("b-sdp", "n-sdp"):
            _, state, models, _, _ = self.build(method)
            self.assertTrue(all(sum(p.numel() for p in m.parameters()) < sum(v.numel() for v in state.values()) for m in models))
        _, _, models, encodings, sync = self.build("bb-sdp")
        with torch.no_grad():
            for model, mapping in zip(models, encodings):
                for name, parameter in model.named_parameters():
                    if name in mapping:
                        parameter.add_(0.123)
        sync.refresh_backward_weights()
        for left, right in zip(models[0].parameters(), models[1].parameters()):
            torch.testing.assert_close(left, right, rtol=0, atol=0)

    def test_schedule_and_budget(self):
        config = Config()
        self.assertEqual(training_steps(config, 50_000, 1), 19_400)
        self.assertEqual(training_steps(replace(config, method="b-sdp", active=4), 50_000, 0.6), 38_800)
        self.assertAlmostEqual(learning_rate(config, 0, 1000), 0.004)
        self.assertAlmostEqual(learning_rate(config, 49, 1000), 0.2)
        self.assertAlmostEqual(learning_rate(config, 999, 1000), 0.002)
        config = replace(config, schedule="multistep")
        for step, expected in [(299, 0.2), (300, 0.02), (600, 0.002), (800, 0.0002)]:
            self.assertAlmostEqual(learning_rate(config, step, 1000), expected)

    def test_no_download_and_deterministic_disjoint_batches(self):
        with patch("torchvision.datasets.CIFAR100", side_effect=RuntimeError("absent")) as dataset:
            with self.assertRaisesRegex(RuntimeError, "No download was attempted"):
                Images("cifar100", "/does/not/exist", True, 0)
            self.assertFalse(dataset.call_args.kwargs["download"])
        config = Config(workers=2, batch_per_worker=2)
        images = Images("synthetic", "unused", True, 0, 16)
        stream = Batches(images, config)
        x0, y0 = stream.get(1, 0)
        x1, _ = stream.get(1, 1)
        self.assertFalse(torch.equal(x0, x1))
        x_repeat, y_repeat = Batches(images, config).get(1, 0)
        torch.testing.assert_close(x_repeat, x0, rtol=0, atol=0)
        torch.testing.assert_close(y_repeat, y0, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()

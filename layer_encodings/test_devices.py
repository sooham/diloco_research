"""Device policies and accumulation correctness, without pretending CUDA exists."""

from copy import deepcopy
import unittest

import torch
from torch import nn

from .devices import AcceleratorCompute, backward_batch, choose_placement
from .model import ResNet18
from .train import parser


class DeviceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def args(self, *options):
        return parser().parse_args(list(options))

    def placement(self, args=None, cuda=0, mps=False, workers=1, rank=0):
        return choose_placement(self.args() if args is None else args, cuda_count=cuda, mps_available=mps,
                                world_size=workers, local_world_size=workers, local_rank=rank)

    def test_autodetection_order_and_explicit_override(self):
        self.assertEqual(self.placement(cuda=1, mps=True).device, "cuda:0")
        self.assertEqual(self.placement(mps=True).device, "mps")
        self.assertEqual(self.placement().device, "cpu")
        self.assertEqual(self.placement(self.args("--device", "cpu"), cuda=1, mps=True).device, "cpu")
        with self.assertRaisesRegex(ValueError, "CUDA was requested"):
            self.placement(self.args("--device", "cuda"))

    def test_shared_12gb_policy_never_uses_nccl(self):
        for rank in range(8):
            placement = self.placement(cuda=1, workers=8, rank=rank)
            self.assertEqual(placement.device, "cuda:0")
            self.assertEqual(placement.backend, "gloo")
            self.assertEqual(placement.parameter_storage, "cpu")
            self.assertEqual(placement.microbatch_size, 4)
            self.assertAlmostEqual(placement.cuda_memory_fraction, 0.75 / 8)
            self.assertTrue(placement.host_compute)
        with self.assertRaisesRegex(ValueError, "require --parameter-storage cpu"):
            self.placement(self.args("--parameter-storage", "device"), cuda=1, workers=8)

    def test_exclusive_cuda_uses_rank_mapping_and_nccl(self):
        placement = self.placement(cuda=8, workers=8, rank=5)
        self.assertEqual(placement.device, "cuda:5")
        self.assertEqual(placement.backend, "nccl")
        self.assertEqual(placement.parameter_storage, "device")
        self.assertEqual(placement.microbatch_size, 64)
        other_rank = self.placement(cuda=8, workers=8, rank=0)
        self.assertEqual(placement.contract(), other_rank.contract())
        with self.assertRaisesRegex(ValueError, "needs one visible GPU per process"):
            self.placement(self.args("--gpu-layout", "exclusive"), cuda=1, workers=8)

    def test_cuda_ipc_is_explicit_resident_ddp_with_gloo_control(self):
        args = self.args("--ddp-reduction", "cuda-ipc")
        for rank in range(8):
            placement = self.placement(args, cuda=1, workers=8, rank=rank)
            self.assertEqual(placement.parameter_storage, "device")
            self.assertEqual(placement.backend, "gloo")
            self.assertFalse(placement.host_compute)
            self.assertEqual(placement.microbatch_size, 4)
            self.assertEqual(placement.contract()["reduction"], "cuda-ipc")
        for flags, cuda, mps, workers in [
            ([], 0, False, 8), ([], 0, True, 8), ([], 1, False, 1),
            (["--engine", "virtual"], 1, False, 1),
            (["--gpu-layout", "exclusive"], 8, False, 8),
            (["--parameter-storage", "cpu"], 1, False, 8),
        ]:
            with self.subTest(flags=flags, cuda=cuda, mps=mps, workers=workers), self.assertRaises(ValueError):
                self.placement(self.args("--ddp-reduction", "cuda-ipc", *flags), cuda=cuda, mps=mps, workers=workers)

    def test_forced_sharing_and_resident_sdp(self):
        placement = self.placement(self.args("--gpu-layout", "shared", "--gpu-index", "1"), cuda=8, workers=8)
        self.assertEqual(placement.device, "cuda:1")
        self.assertEqual(placement.backend, "gloo")
        placement = self.placement(self.args("--method", "n-sdp", "--active", "4"), cuda=8, workers=8)
        self.assertEqual(placement.backend, "nccl")
        self.assertEqual(placement.parameter_storage, "device")
        for method in ("b-sdp", "n-sdp", "bb-sdp"):
            placement = self.placement(self.args("--method", method), cuda=1, workers=8)
            self.assertEqual(placement.reduction, "cuda-ipc")
            self.assertEqual(placement.parameter_storage, "device")
            self.assertEqual(placement.backend, "gloo")
            self.assertFalse(placement.host_compute)
            for flags in (("--reduction", "allreduce"), ("--parameter-storage", "cpu")):
                with self.assertRaises(ValueError):
                    self.placement(self.args("--method", method, *flags), cuda=1, workers=8)
            virtual = self.placement(self.args("--method", method), cuda=1)
            self.assertEqual(virtual.parameter_storage, "device")
            self.assertEqual(virtual.reduction, "allreduce")

    def test_invalid_topologies_and_memory_limits(self):
        with self.assertRaisesRegex(ValueError, "single-node"):
            choose_placement(self.args(), cuda_count=1, mps_available=False, world_size=8, local_world_size=4)
        with self.assertRaisesRegex(ValueError, "Multiple torchrun processes"):
            self.placement(self.args("--engine", "virtual"), cuda=1, workers=8)
        with self.assertRaisesRegex(ValueError, "total capacity"):
            self.placement(self.args("--cuda-memory-fraction", "0.2"), cuda=1, workers=8)
        with self.assertRaisesRegex(ValueError, "outside the visible"):
            self.placement(self.args("--gpu-index", "2"), cuda=1)
        with self.assertRaisesRegex(ValueError, "Microbatch size"):
            self.placement(self.args("--microbatch-size", "65"))

    def test_distributed_mps_uses_cpu_ddp(self):
        placement = self.placement(mps=True, workers=8)
        self.assertEqual(placement.device, "mps")
        self.assertTrue(placement.host_compute)
        self.assertEqual(placement.backend, "gloo")

    def test_uneven_microbatches_preserve_full_batch_gradient(self):
        torch.manual_seed(21)
        full = ResNet18(width=8)
        accumulated = deepcopy(full)
        x, y = torch.randn(5, 3, 32, 32), torch.tensor([1, 4, 8, 2, 3])
        loss = nn.functional.cross_entropy(full(x), y)
        loss.backward()
        total, _ = backward_batch(accumulated, x, y, "cpu", microbatch_size=2)
        self.assertAlmostEqual(total / len(y), float(loss.detach()), places=5)
        for left, right in zip(full.parameters(), accumulated.parameters()):
            torch.testing.assert_close(left.grad, right.grad, rtol=5e-4, atol=3e-6)

    def test_functional_compute_preserves_leaf_parameters_and_gradients(self):
        torch.manual_seed(23)
        model = ResNet18(width=8)
        reference = deepcopy(model)
        originals = dict(model.named_parameters())
        wrapper = AcceleratorCompute(model, "cpu")
        x, y = torch.randn(2, 3, 32, 32), torch.tensor([1, 2])
        nn.functional.cross_entropy(wrapper(x), y).backward()
        nn.functional.cross_entropy(reference(x), y).backward()
        for (name, parameter), reference_parameter in zip(model.named_parameters(), reference.parameters()):
            self.assertIs(parameter, originals[name])
            self.assertTrue(parameter.is_leaf)
            torch.testing.assert_close(parameter.grad, reference_parameter.grad, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()

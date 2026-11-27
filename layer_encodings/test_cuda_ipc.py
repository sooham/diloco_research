"""Shared-buffer semantics on CPU; opt-in real CUDA IPC checks with --cuda.

The CPU tests use actual independent processes and shared-memory allocations.
They validate the reducer against PyTorch DDP, including bucket rebuilding and
optimizer momentum. Only the separate CUDA invocation tests exported handles,
GPU visibility, device residency and producer/consumer cleanup.
"""

from copy import deepcopy
from datetime import timedelta
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

from .cuda_ipc import CudaIpcAverager, SharedBufferAverager, cuda_ipc_hook
from .config import Config
from .devices import backward_batch
from .masks import encoding_for, make_plan
from .model import ResNet18, initial_state, make_worker
from .sync import Synchronizer, Traffic, ddp_counting_hook


def _model():
    return nn.Sequential(nn.Linear(7, 16), nn.Tanh(), nn.Linear(16, 32), nn.Tanh(),
                         nn.Linear(32, 16), nn.Tanh(), nn.Linear(16, 4))


def _worker(rank, world, root, buffers, mismatch=False, cuda=False):
    torch.set_num_threads(1)
    device = torch.device("cuda:0" if cuda else "cpu")
    if cuda:
        torch.cuda.set_device(device)
        torch.cuda.set_per_process_memory_fraction(0.6 / world, device)
        torch.backends.cuda.matmul.allow_tf32 = False
    dist.init_process_group("gloo", rank=rank, world_size=world,
                            init_method=(Path(root) / "rendezvous").as_uri(), timeout=timedelta(seconds=45))
    try:
        if mismatch:
            state = SharedBufferAverager(buffers[rank], buffers[-1], buffers[:-1] if rank == 0 else None, {})
            try:
                state.average(torch.ones(4), ("different-parameter-order", rank))
            except RuntimeError as exc:
                assert "disagree" in str(exc)
            else:
                raise AssertionError("Mismatched buckets were accepted")
            state.close()
            return
        # Two CUDA lifetimes exercise fresh IPC tickets after all imported
        # views have been released; three ranks exercise multiple consumers.
        for cycle in range(2 if cuda else 1):
            torch.manual_seed(617 + cycle)
            reference = _model().to(device)
            custom = deepcopy(reference)
            traffic, reference_traffic = Traffic(), Traffic()
            state = (CudaIpcAverager(custom, traffic) if cuda else SharedBufferAverager(
                buffers[rank], buffers[-1], buffers[:-1] if rank == 0 else None,
                {id(p): name for name, p in custom.named_parameters()}, traffic))
            kwargs = {"broadcast_buffers": False, "gradient_as_bucket_view": True,
                      "bucket_cap_mb": 0.001, "device_ids": [0] if cuda else None}
            baseline, candidate = DDP(reference, **kwargs), DDP(custom, **kwargs)
            baseline.register_comm_hook(reference_traffic, ddp_counting_hook)
            candidate.register_comm_hook(state, cuda_ipc_hook)
            optimizers = [torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=0.0005)
                          for model in (baseline, candidate)]
            for step in range(5):
                generator = torch.Generator().manual_seed(117 + step * world + rank)
                x = torch.randn(5, 7, generator=generator)
                y = torch.randint(0, 4, (5,), generator=generator)
                optimizers[0].zero_grad(set_to_none=True)
                backward_batch(baseline, x, y, device, microbatch_size=2)
                optimizers[0].step()
                # Deliberately skew arrivals to exercise buffer-reuse barriers.
                time.sleep(0.01 * ((rank + step) % world))
                optimizers[1].zero_grad(set_to_none=True)
                with patch.object(dist, "all_reduce", side_effect=AssertionError("Custom hook called all_reduce")):
                    backward_batch(candidate, x, y, device, microbatch_size=2)
                    optimizers[1].step()
                for left, right in zip(reference.parameters(), custom.parameters()):
                    torch.testing.assert_close(left, right, rtol=2e-5, atol=2e-6)
                    torch.testing.assert_close(left.grad, right.grad, rtol=2e-5, atol=2e-6)
                    a = optimizers[0].state[left]["momentum_buffer"]
                    b = optimizers[1].state[right]["momentum_buffer"]
                    torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-6)
                    assert right.device == right.grad.device == b.device == device
            expected_bytes = 5 * sum(p.numel() * p.element_size() for p in custom.parameters())
            assert traffic.training_cuda_ipc_input_bytes == expected_bytes
            assert traffic.training_cuda_ipc_input_bytes == reference_traffic.training_collective_input_bytes
            assert traffic.training_collective_input_bytes == 0
            assert traffic.training_cuda_ipc_reductions > 5  # Real multiple/rebuilt buckets.
            state.close()
            assert state.closed and state.local_input is None and state.result is None
            del candidate, baseline, state, optimizers, reference, custom
        (Path(root) / f"rank-{rank}.json").write_text(json.dumps({"passed": True, "cuda": cuda}))
    finally:
        dist.destroy_process_group()


def _sdp_worker(rank, world, root, buffers, cuda):
    """Check real masked ResNet gradients/SGD/refresh/assembly across 3 ranks."""
    torch.set_num_threads(1)
    device = torch.device("cuda:0" if cuda else "cpu")
    if cuda:
        torch.cuda.set_device(device)
        torch.cuda.set_per_process_memory_fraction(0.6 / world, device)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    dist.init_process_group("gloo", rank=rank, world_size=world,
                            init_method=(Path(root) / "rendezvous").as_uri(), timeout=timedelta(seconds=60))
    try:
        # 3 ranks at 4/8 coverage produce unequal (1 or 2) coordinate owner
        # counts. Full coverage must also reduce correctly for every method.
        cases = [(method, active) for method in ("b-sdp", "n-sdp", "bb-sdp") for active in (4, 8)] + [("ddp", 8)]
        for method, active in cases:
            config = Config(method=method, workers=world, active=active, width=8, batch_per_worker=3)
            plan = make_plan(config)
            initial = initial_state(config)
            shapes = {name: tuple(value.shape) for name, value in initial.items()}
            reference, encodings = make_worker(config, plan, rank, initial)
            candidate = deepcopy(reference).to(device)
            reference_sync = Synchronizer(config, plan, shapes, [reference], [encodings], True)
            candidate_sync = Synchronizer(config, plan, shapes, [candidate], [encodings], True)
            state = (CudaIpcAverager(candidate, candidate_sync.traffic, shapes=shapes, config=config, plan=plan)
                     if cuda else SharedBufferAverager(buffers[rank], buffers[-1], buffers[:-1] if rank == 0 else None,
                                                      {}, candidate_sync.traffic))
            candidate_sync.attach_ipc(state)
            # Analytic owner-mean fixture independent of the distributed
            # reference: a rank contributes rank+1 only to coordinates it owns.
            for parameter in candidate.parameters():
                if parameter.requires_grad:
                    parameter.grad = torch.full_like(parameter, rank + 1)
            state.local_input.fill_(12345)  # Missing coordinates MUST be cleared.
            with patch.object(dist, "all_reduce", side_effect=AssertionError("IPC used Gloo tensor averaging")):
                candidate_sync.gradients()
            for name, parameter in candidate.named_parameters():
                if name not in encodings:
                    assert parameter.grad is None
                    continue
                total, count = torch.zeros(shapes[name]), torch.zeros(shapes[name])
                for peer in range(world):
                    mapping = encoding_for(name, shapes[name], config, plan, peer)
                    if mapping is not None:
                        local = mapping.take(torch.ones(shapes[name]))
                        mapping.add(total, local * (peer + 1))
                        mapping.add(count, local)
                expected = encodings[name].take(total / count)
                torch.testing.assert_close(parameter.grad.cpu(), expected, rtol=0, atol=0)
            for field in vars(candidate_sync.traffic):
                setattr(candidate_sync.traffic, field, 0)
            optimizers = [torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.01,
                                         momentum=0.9, weight_decay=0.0005) for model in (reference, candidate)]
            snapshot = snapshot_copy = None
            tolerance = {"rtol": 2e-3, "atol": 2e-4} if cuda else {"rtol": 3e-5, "atol": 2e-6}
            for step in range(2):
                generator = torch.Generator().manual_seed(719 + world * step + rank)
                x, y = torch.randn(3, 3, 32, 32, generator=generator), torch.randint(0, 100, (3,), generator=generator)
                for model, optimizer, sync, where in ((reference, optimizers[0], reference_sync, "cpu"),
                                                     (candidate, optimizers[1], candidate_sync, device)):
                    optimizer.zero_grad(set_to_none=True)
                    backward_batch(model, x, y, where, microbatch_size=2)
                    if sync is candidate_sync:
                        with patch.object(dist, "all_reduce", side_effect=AssertionError("IPC used Gloo tensor averaging")):
                            sync.gradients()
                            optimizer.step()
                            sync.refresh_backward_weights()
                    else:
                        sync.gradients()
                        optimizer.step()
                        sync.refresh_backward_weights()
                for left, right in zip(reference.parameters(), candidate.parameters()):
                    torch.testing.assert_close(left, right.detach().cpu(), **tolerance)
                    if left.requires_grad:
                        torch.testing.assert_close(left.grad, right.grad.cpu(), **tolerance)
                        a, b = optimizers[0].state[left]["momentum_buffer"], optimizers[1].state[right]["momentum_buffer"]
                        torch.testing.assert_close(a, b.cpu(), **tolerance)
                        assert right.device == right.grad.device == b.device == device
                    else:
                        assert right.grad is None and right not in optimizers[1].state
                if snapshot is not None:
                    for name in snapshot:
                        torch.testing.assert_close(snapshot[name].cpu(), snapshot_copy[name], rtol=0, atol=0)
                union = reference_sync.assembled_state()
                with patch.object(dist, "all_reduce", side_effect=AssertionError("IPC used Gloo tensor assembly")):
                    snapshot = candidate_sync.assembled_state()
                snapshot_copy = {name: value.cpu().clone() for name, value in snapshot.items()}
                if rank == 0:
                    for name in union:
                        torch.testing.assert_close(union[name], snapshot_copy[name], **tolerance)
                        assert snapshot[name].device == device
            traffic = candidate_sync.traffic
            phases = 2 if method == "bb-sdp" and active < 8 else 1
            full_bytes = candidate_sync.numel * 4
            assert traffic.training_cuda_ipc_input_bytes == 2 * phases * full_bytes
            assert traffic.training_cuda_ipc_reductions == 2 * phases
            assert traffic.evaluation_cuda_ipc_input_bytes == 2 * full_bytes
            assert traffic.training_collective_input_bytes == traffic.evaluation_collective_input_bytes == 0
            state.close()
            candidate_sync.ipc = None
        (Path(root) / f"rank-{rank}.json").write_text(json.dumps({"passed": True, "cuda": cuda}))
    finally:
        dist.destroy_process_group()


def _launch(*, cuda=False, mismatch=False, sdp=False):
    world = 3
    capacity = sum(p.numel() for p in (ResNet18(width=8) if sdp else _model()).parameters())
    buffers = None if cuda else [torch.zeros(capacity).share_memory_() for _ in range(world + 1)]
    with tempfile.TemporaryDirectory(prefix="layer-ipc-test-") as root:
        function = _sdp_worker if sdp else _worker
        args = (world, root, buffers, cuda) if sdp else (world, root, buffers, mismatch, cuda)
        context = mp.spawn(function, args=args, nprocs=world, join=False)
        deadline = time.monotonic() + 150
        try:
            while not context.join(timeout=1):
                if time.monotonic() >= deadline:
                    raise TimeoutError("Shared-buffer test exceeded 150 seconds")
        finally:
            for process in context.processes:
                if process.is_alive():
                    process.terminate()
            for process in context.processes:
                process.join(timeout=5)
                if process.is_alive():
                    process.kill()
                    process.join(timeout=5)
        if not mismatch:
            for rank in range(world):
                assert json.loads((Path(root) / f"rank-{rank}.json").read_text())["passed"]


class SharedProtocolTests(unittest.TestCase):
    def test_sdp_masks_and_full_coverage_match_owner_means_and_gloo_training(self):
        _launch(sdp=True)

    def test_three_process_protocol_matches_ddp_updates_and_momentum(self):
        _launch()

    def test_mismatched_bucket_order_is_rejected_by_all_ranks(self):
        _launch(mismatch=True)

    @unittest.skipIf(torch.cuda.is_available() and sys.platform == "linux", "CUDA hardware present")
    def test_cuda_path_cannot_silently_fall_back_to_cpu(self):
        with self.assertRaisesRegex(ValueError, "Linux.*CUDA"):
            CudaIpcAverager(_model(), Traffic())


if __name__ == "__main__":
    if sys.argv[1:] == ["--cuda"]:
        if not torch.cuda.is_available() or sys.platform != "linux":
            raise SystemExit("--cuda requires Linux and an NVIDIA GPU; no CPU fallback")
        _launch(cuda=True)
        _launch(cuda=True, sdp=True)
        print("CUDA IPC: three ranks, two buffer lifetimes, rebuilt buckets, gradients/SGD momentum agree with Gloo DDP")
        print("CUDA IPC: SDP owner means, masked/full coverage, SGD, BB refresh and full-model assembly agree with CPU/Gloo")
    else:
        unittest.main()

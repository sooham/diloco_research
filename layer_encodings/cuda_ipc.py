"""GPU-resident DDP/SDP averaging between processes on ONE CUDA GPU.

This is an explicit custom DDP communication hook, not a Gloo CUDA all-reduce.
Each process owns one persistent input buffer. Rank zero maps the other inputs
via CUDA IPC and owns a result buffer mapped by all other ranks. Tensor payloads
never enter Gloo. It exchanges CPU metadata and completion barriers only.

The deliberately synchronous protocol sacrifices compute/communication overlap:
publish completed inputs -> rank-zero GPU sum -> completed result -> consume.
Device synchronization makes completion visible BEFORE the CPU barriers. A CPU
barrier alone says nothing about asynchronous CUDA kernels. The final barrier
prevents overwriting a result while a peer still reads it.

We reuse PyTorch's CUDA tensor serialization/refcount machinery. Its reduction
helpers are internal APIs, isolated here; the CUDA validation command must be
run when changing PyTorch/builds. CPU protocol tests cannot validate CUDA IPC.
"""

import gc
import os
import socket
import sys
import time

import torch
import torch.distributed as dist
from torch.multiprocessing.reductions import reduce_tensor, rebuild_cuda_tensor

from .devices import synchronize_device
from .masks import encoding_for


def _gather_metadata(value):
    """Trusted local ranks only; value must contain metadata, never tensors."""
    values = [None] * dist.get_world_size()
    dist.all_gather_object(values, value)
    return values


class SharedBufferAverager:
    """Shared-buffer protocol, also exercised with real CPU shared-memory tests.

    Only CudaIpcAverager constructs this for production. CPU shared-memory test
    buffers let us check rank ordering, bucket rebuilding, no_sync, and SGD
    semantics locally; they do not emulate CUDA transport or its visibility.
    """
    def __init__(self, local_input, result, inputs, parameter_names, traffic=None):
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        self.local_input, self.result, self.inputs = local_input, result, inputs
        self.parameter_names = parameter_names
        self.traffic = traffic
        self.device = local_input.device
        self.calls = 0
        self.seconds = 0.0
        self.closed = False

    def average(self, buffer, signature, *, record=True):
        """DDP: every coordinate has world_size owners."""
        return self._reduce(buffer, signature, divisor=self.world_size, record=record)

    def sum(self, buffer, signature, *, evaluation=False):
        """SDP: sum masked inputs; Synchronizer divides by coordinate owners."""
        return self._reduce(buffer, signature, divisor=1, evaluation=evaluation)

    @torch.no_grad()
    def _reduce(self, buffer, signature, *, divisor, record=True, evaluation=False):
        if self.closed:
            raise RuntimeError("Shared gradient reducer is closed")
        began = time.perf_counter()
        count = buffer.numel()
        if (buffer.device != self.device or buffer.dtype != self.local_input.dtype
                or not buffer.is_contiguous() or count > self.local_input.numel()):
            raise ValueError("Gradient bucket exceeds the shared buffer or has a different device/dtype/layout")
        # Match standard DDP's divide-before-sum convention. This avoids an
        # unnecessarily large intermediate sum; roundoff may still differ.
        self.local_input[:count].copy_(buffer)
        if divisor != 1:
            self.local_input[:count].div_(divisor)
        synchronize_device(self.device)
        # Gathering metadata doubles as the ready barrier. Check parameter
        # identities as well as sizes: DDP can rebuild/reorder buckets after
        # the first backward, and equal-sized buckets need not mean equal data.
        ready = _gather_metadata((self.calls, signature, count, str(buffer.dtype), divisor, evaluation))
        if any(item != ready[0] for item in ready):
            raise RuntimeError("Ranks disagree on the gradient bucket/order")
        if self.rank == 0:
            self.result[:count].copy_(self.inputs[0][:count])
            for peer in self.inputs[1:]:
                self.result[:count].add_(peer[:count])
            synchronize_device(self.device)
        dist.barrier()  # Rank-zero CUDA sum has completed before this barrier.
        buffer.copy_(self.result[:count])
        synchronize_device(self.device)
        dist.barrier()  # All consumers finished; buffers may now be reused.
        self.calls += 1
        if record:
            if not evaluation:
                self.seconds += time.perf_counter() - began
            if self.traffic is not None:
                prefix = "evaluation" if evaluation else "training"
                field = prefix + "_cuda_ipc_input_bytes"
                setattr(self.traffic, field, getattr(self.traffic, field) + buffer.numel() * buffer.element_size())
                field = prefix + "_cuda_ipc_reductions"
                setattr(self.traffic, field, getattr(self.traffic, field) + 1)
        return buffer

    def close(self):
        """Collective normal shutdown: release imported views before producers.

        Call only after successful work on ALL ranks, never in an exception
        handler. torchrun terminates peers if a rank fails; there is no retry.
        """
        if self.closed:
            return
        synchronize_device(self.device)
        dist.barrier()
        self.inputs = None  # Rank zero releases peer-owned input mappings.
        if self.rank != 0:
            self.result = None  # Peers release rank-zero-owned result mapping.
        gc.collect()
        dist.barrier()  # Producers remain alive until all imports are released.
        self.local_input = self.result = None
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.ipc_collect()
        self.closed = True


def _export(tensor):
    # One call PER consumer is essential: each call creates a distinct IPC
    # refcount ticket. Broadcasting one ticket to many consumers is incorrect.
    rebuild, metadata = reduce_tensor(tensor)
    if rebuild is not rebuild_cuda_tensor:
        raise RuntimeError("Expected CUDA IPC metadata; refusing a tensor-copy fallback")
    return metadata


class CudaIpcAverager(SharedBufferAverager):
    def __init__(self, model, traffic, *, shapes=None, config=None, plan=None):
        if sys.platform != "linux" or not torch.cuda.is_available():
            raise ValueError("CUDA IPC requires Linux and a CUDA-enabled PyTorch/NVIDIA GPU")
        if not dist.is_initialized() or dist.get_backend() != "gloo" or dist.get_world_size() < 2:
            raise ValueError("CUDA IPC needs a single-node Gloo control group with at least two ranks")
        parameters = list(model.named_parameters())
        device = parameters[0][1].device
        if device.type != "cuda" or any(p.device != device or p.dtype != torch.float32
                                        or p.layout != torch.strided for _, p in parameters):
            raise ValueError("CUDA IPC supports dense FP32 models wholly resident on one GPU")
        if list(model.buffers()):
            raise ValueError("CUDA IPC path supports the buffer-free GroupNorm model only")
        if shapes is None:
            shapes = {name: tuple(p.shape) for name, p in parameters}
            if any(not p.requires_grad for _, p in parameters):
                raise ValueError("Masked parameters require a common global shape/ownership plan")
        elif config is None or plan is None:
            raise ValueError("Global shapes require the common config and ownership plan")
        if config is not None:
            # Local SDP shapes intentionally differ. Check each local model
            # against its row of the COMMON mask, rather than comparing local
            # tensors between ranks as the original DDP-only path did.
            rank = dist.get_rank()
            expected = {}
            for name, shape in shapes.items():
                encoding = encoding_for(name, shape, config, plan, rank)
                if encoding is not None:
                    local_shape = list(shape)
                    if encoding.axis is not None:
                        local_shape[encoding.axis] = len(encoding.indices)
                    expected[name] = (tuple(local_shape), True)
                elif config.method == "bb-sdp":
                    expected[name] = (tuple(shape), False)
            if {name: (tuple(p.shape), p.requires_grad) for name, p in parameters} != expected:
                raise ValueError("Local model does not match its declared ownership mask")
        properties = torch.cuda.get_device_properties(device)
        identity = {"host": socket.gethostname(), "device_index": device.index,
                    "uuid": str(getattr(properties, "uuid", "") or ""),
                    "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                    "global_shapes": [(name, tuple(shape)) for name, shape in shapes.items()],
                    "config": config.as_dict() if config is not None else None,
                    "plan": plan.as_dict() if plan is not None else None}
        identities = _gather_metadata(identity)
        if not identity["uuid"] or any(item != identities[0] for item in identities):
            raise ValueError("CUDA IPC requires the same global shape/ownership plan and physical GPU/visible-device mapping on every rank")
        if torch.cuda.memory.get_allocator_backend() != "native":
            raise ValueError("CUDA IPC requires PyTorch's native CUDA caching allocator")
        # Large buffers exported by CUDA IPC must use shareable cudaMalloc
        # allocations; reject expandable segments rather than silently staging.
        allocator = os.environ.get("PYTORCH_ALLOC_CONF", os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""))
        if "expandable_segments:true" in allocator.replace(" ", "").lower():
            raise ValueError("Disable expandable_segments for CUDA IPC buffer sharing")
        rank, world = dist.get_rank(), dist.get_world_size()
        capacity = sum(torch.Size(shape).numel() for shape in shapes.values())
        local_input = torch.zeros(capacity, dtype=torch.float32, device=device)
        result = torch.zeros_like(local_input) if rank == 0 else None
        synchronize_device(device)
        # Only rank zero imports inputs; each peer imports the result. No tensor
        # object is pickled into the Gloo collective, only CUDA handle metadata.
        exports = {"input": _export(local_input) if rank != 0 else None,
                   "results": [None] + [_export(result) for _ in range(world - 1)] if rank == 0 else None}
        handles = _gather_metadata(exports)
        inputs = ([local_input] + [rebuild_cuda_tensor(*item["input"]) for item in handles[1:]]
                  if rank == 0 else None)
        if rank != 0:
            result = rebuild_cuda_tensor(*handles[0]["results"][rank])
        super().__init__(local_input, result, inputs, {id(p): name for name, p in parameters}, traffic)
        self.buffer_bytes_owned = capacity * 4 * (2 if rank == 0 else 1)
        self.buffer_bytes_mapped = capacity * 4 * (world - 1 if rank == 0 else 1)
        # Fail early if imports/visibility are broken, before accepting a run.
        probe = torch.full((min(8, capacity),), float(rank + 1), device=device)
        self.average(probe, ("startup-probe",), record=False)
        torch.testing.assert_close(probe, torch.full_like(probe, (world + 1) / 2), rtol=1e-6, atol=1e-6)
        dist.barrier()

    def description(self):
        return {"gradient_transport": "CUDA IPC shared buffers; rank-zero GPU sum",
                "control_backend": "gloo", "startup_probe": "passed",
                "owned_buffer_bytes": self.buffer_bytes_owned,
                "mapped_peer_buffer_bytes": self.buffer_bytes_mapped,
                "note": "Mapped bytes alias peer allocations; not extra physical VRAM. No measured speedup/12GB-fit claim."}


def cuda_ipc_hook(state, bucket):
    """DDP hook returns an already-completed future after every GPU consumer."""
    names = tuple(state.parameter_names[id(p)] for p in bucket.parameters())
    reduced = state.average(bucket.buffer(), (bucket.index(), names))
    future = torch.futures.Future()
    future.set_result(reduced)
    return future

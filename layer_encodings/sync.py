"""Gradient-before-optimizer synchronization, with explicit tensor encodings.

Masked sums use the parameter device: CPU/Gloo, CUDA/NCCL, or CUDA IPC.
Logical workers reduce locally on CPU/MPS/CUDA. Dense zero-padded payloads
are a correctness implementation and do not establish sparse network savings.
"""

import torch
import torch.distributed as dist
from torch.distributed.algorithms.ddp_comm_hooks import default_hooks

from .masks import owner_divisor


class Traffic:
    def __init__(self):
        self.training_collective_input_bytes = 0
        self.evaluation_collective_input_bytes = 0
        # CUDA IPC inputs are local shared-device payloads, not Gloo collective
        # inputs or network traffic. Control messages and initialization excluded.
        self.training_cuda_ipc_input_bytes = 0
        self.training_cuda_ipc_reductions = 0
        self.evaluation_cuda_ipc_input_bytes = 0
        self.evaluation_cuda_ipc_reductions = 0

    def record(self, tensor, evaluation=False):
        field = "evaluation_collective_input_bytes" if evaluation else "training_collective_input_bytes"
        setattr(self, field, getattr(self, field) + tensor.numel() * tensor.element_size())

    def as_dict(self):
        return vars(self).copy()


def ddp_counting_hook(traffic, bucket):
    """Preserve PyTorch's standard mean all-reduce and count submitted bytes."""
    traffic.record(bucket.buffer())
    return default_hooks.allreduce_hook(None, bucket)


class Synchronizer:
    """Owner-normalized sums shared by full-model DDP and all SDP variants.

    With IPC we pack the full global coordinate vector once per phase. Missing
    blocks/channels contribute zeros. This avoids one CPU barrier per parameter
    and reuses the existing persistent IPC input buffer as packing workspace.
    No gradient, parameter or optimizer tensor is staged through CPU here.
    """
    def __init__(self, config, plan, shapes, models, encodings, distributed=False):
        self.config, self.plan, self.shapes = config, plan, shapes
        self.models, self.distributed = models, distributed
        self.parameters = [dict(model.named_parameters()) for model in models]
        self.device = next(models[0].parameters()).device
        if any(p.device != self.device for params in self.parameters for p in params.values()):
            raise ValueError("Local workers must share the same parameter device")
        self.encodings = [{name: encoding.on(self.device) for name, encoding in mapping.items()}
                          for mapping in encodings]
        divisors = {name: owner_divisor(name, shape, config, plan) for name, shape in shapes.items()}
        # Compute this fixed list on CPU once, avoiding per-step GPU .item().
        self.refresh_names = [name for name, count in divisors.items()
                              if count.numel() == 1 and count.item() != config.workers]
        self.divisors = {name: value.to(self.device) for name, value in divisors.items()}
        self.offsets, self.numel = {}, 0
        for name, shape in shapes.items():
            size = torch.Size(shape).numel()
            self.offsets[name] = (self.numel, self.numel + size)
            self.numel += size
        self.traffic = Traffic()
        self.ipc = None

    def attach_ipc(self, ipc):
        if not self.distributed or len(self.models) != 1:
            raise ValueError("IPC requires one local model per distributed rank")
        if ipc.local_input.device != self.device or ipc.local_input.numel() != self.numel:
            raise ValueError("IPC buffer must match the full global coordinate vector")
        self.ipc = ipc

    def reduce(self, tensor, evaluation=False):
        if self.distributed:
            if tensor.device.type == "cuda" and dist.get_backend() != "nccl":
                raise ValueError("CUDA tensor all-reduce requires NCCL; use IPC for shared CUDA")
            self.traffic.record(tensor, evaluation)
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)

    def _add_owned(self, name, total, gradients):
        for parameters, encodings in zip(self.parameters, self.encodings):
            if name not in encodings:
                continue
            value = parameters[name].grad if gradients else parameters[name].detach()
            if value is None:
                raise RuntimeError(f"Owned parameter has no gradient: {name}")
            encodings[name].add(total, value)

    def _averages(self, names, *, gradients=False, evaluation=False, phase):
        if self.ipc is not None:
            packed = self.ipc.local_input
            # Clear ALL slots, including absent blocks and slots excluded from
            # BB refresh. Otherwise stale gradients/weights can leak into a sum.
            packed.zero_()
            for name in names:
                begin, end = self.offsets[name]
                self._add_owned(name, packed[begin:end].view(self.shapes[name]), gradients)
            self.ipc.sum(packed, (phase, tuple(names)), evaluation=evaluation)
            for name in names:
                begin, end = self.offsets[name]
                # Out-of-place division gives evaluation state its own storage;
                # a later reuse of the packing buffer cannot mutate a snapshot.
                yield name, packed[begin:end].view(self.shapes[name]) / self.divisors[name]
        else:
            for name in names:
                total = torch.zeros(self.shapes[name], device=self.device)
                self._add_owned(name, total, gradients)
                self.reduce(total, evaluation)
                yield name, total.div_(self.divisors[name])

    @torch.no_grad()
    def gradients(self):
        for name, average in self._averages(list(self.shapes), gradients=True, phase="gradient"):
            for parameters, encodings in zip(self.parameters, self.encodings):
                if name in encodings:
                    parameters[name].grad.copy_(encodings[name].take(average))

    @torch.no_grad()
    def refresh_backward_weights(self):
        if self.config.method != "bb-sdp" or not self.refresh_names:
            return
        # Only owners publish an updated weight. All ranks, including frozen
        # nonowners, receive it for the next full forward/input backward.
        for name, average in self._averages(self.refresh_names, phase="backward-refresh"):
            for parameters in self.parameters:
                parameters[name].copy_(average)

    @torch.no_grad()
    def assembled_state(self):
        # Union of owner weights, not an ensemble of subnetwork predictions.
        keep = not self.distributed or dist.get_rank() == 0
        state = {}
        for name, average in self._averages(list(self.shapes), evaluation=True, phase="evaluation"):
            if keep:
                state[name] = average
        return state

"""Gradient-before-optimizer synchronization, with explicit tensor encodings.

CPU distributed SDP uses dense zero-padded collectives as a transparent
correctness implementation. It MUST NOT be credited with sparse network savings.
The virtual path sends no network messages and can execute on one MPS device.
"""

import torch
import torch.distributed as dist
from torch.distributed.algorithms.ddp_comm_hooks import default_hooks

from .masks import owner_divisor


class Traffic:
    def __init__(self):
        self.training_collective_input_bytes = 0
        self.evaluation_collective_input_bytes = 0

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
    def __init__(self, config, plan, shapes, models, encodings, distributed=False):
        self.config, self.plan, self.shapes = config, plan, shapes
        self.models, self.encodings, self.distributed = models, encodings, distributed
        self.parameters = [dict(model.named_parameters()) for model in models]
        self.divisors = {name: owner_divisor(name, shape, config, plan) for name, shape in shapes.items()}
        self.traffic = Traffic()

    def reduce(self, tensor, evaluation=False):
        if self.distributed:
            self.traffic.record(tensor, evaluation)
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)

    @torch.no_grad()
    def gradients(self):
        for name, shape in self.shapes.items():
            # Stream one global tensor at a time instead of materializing every
            # worker's full gradient vector. All ranks visit the same names.
            total = torch.zeros(shape)
            for parameters, encodings in zip(self.parameters, self.encodings):
                if name in encodings:
                    gradient = parameters[name].grad
                    if gradient is None:
                        raise RuntimeError(f"Owned parameter has no gradient: {name}")
                    encodings[name].add(total, gradient.detach().cpu())
            self.reduce(total)
            total.div_(self.divisors[name])
            for parameters, encodings in zip(self.parameters, self.encodings):
                if name in encodings:
                    parameter = parameters[name]
                    parameter.grad.copy_(encodings[name].take(total).to(parameter.device))

    @torch.no_grad()
    def refresh_backward_weights(self):
        if self.config.method != "bb-sdp":
            return
        for name, shape in self.shapes.items():
            # Only block parameters with nonowners require refresh; stem/head/
            # projections already receive identical gradient/optimizer updates.
            if self.divisors[name].numel() != 1 or self.divisors[name].item() == self.config.workers:
                continue
            total = torch.zeros(shape)
            for parameters, encodings in zip(self.parameters, self.encodings):
                if name in encodings:
                    total.add_(parameters[name].detach().cpu())
            self.reduce(total)
            total.div_(self.divisors[name])
            for parameters in self.parameters:
                parameters[name].copy_(total.to(parameters[name].device))

    @torch.no_grad()
    def assembled_state(self):
        # Evaluation gathers the UNION of weights, not an ensemble of logits.
        # All ranks participate; only rank zero retains the assembled tensors.
        keep = not self.distributed or dist.get_rank() == 0
        state = {}
        for name, shape in self.shapes.items():
            total = torch.zeros(shape)
            for parameters, encodings in zip(self.parameters, self.encodings):
                if name in encodings:
                    encodings[name].add(total, parameters[name].detach().cpu())
            self.reduce(total, evaluation=True)
            if keep:
                state[name] = total / self.divisors[name]
        return state

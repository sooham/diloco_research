"""Scalar diagnostics only. No additional tensor exchange or gradient changes."""
import math
import time
from collections import defaultdict

import torch


def component(name):
    return '.'.join(name.split('.')[:2]) if name.startswith('blocks.') else name.split('.')[0]


class CompileTimer:
    """Per-worker time inside TorchDynamo compilation callbacks."""

    def __init__(self):
        from torch._dynamo import on_compile_start, on_compile_end
        self.seconds = 0.
        on_compile_start(self.start)
        on_compile_end(self.end)

    def start(self, _args):
        self.started = time.monotonic()

    def end(self, _args):
        self.seconds += time.monotonic() - self.started


class Changes:
    """Accumulate squared norms on the local device, then transfer the small table once."""

    def __init__(self):
        self.totals = {}

    def record(self, name, key, tensor):
        item = component(name), key
        square = torch.linalg.vector_norm(tensor).square()
        self.totals[item] = self.totals.get(item, 0) + square

    def export(self):
        result = defaultdict(dict)
        if self.totals:
            for (block, key), value in zip(self.totals, torch.stack(list(self.totals.values())).tolist()):
                result[block][key] = math.sqrt(value)
        return dict(result)


def summarize(workers, h, seconds, sync_seconds, targets, lr):
    parts = defaultdict(list)
    for info in workers.values():
        for block, numbers in info['diagnostics']['norms'].items():
            parts[block].append(numbers)
    blocks = {}
    for block, values in parts.items():
        count = len(values)
        individual = [v['delta'] for v in values]
        ref = values[0]['reference']
        mean = values[0]['mean_delta']
        squares = sum(d*d for d in individual)
        # ||sum d_i||^2 - sum ||d_i||^2 = sum_{i != j} <d_i,d_j>.
        denom = sum(a*b for i, a in enumerate(individual) for j, b in enumerate(individual) if i != j)
        blocks[block] = dict(individual=individual, drift=[d/ref if ref else None for d in individual],
                             mean_delta=mean, variance=max(0., squares/count - mean**2),
                             norm_weighted_pair_cosine=((count*mean)**2 - squares)/denom if denom else None,
                             momentum=values[0]['momentum'], update=values[0]['update'])
    return dict(blocks=blocks, lr=lr, tokens=targets, tokens_per_second=targets/seconds,
                mean_loss=sum(w['losses']['mean'] for w in workers.values())/len(workers),
                synchronization_fraction=sync_seconds/seconds,
                max_wait_seconds=max(w['diagnostics']['wait_seconds'] for w in workers.values()),
                clipped_fraction=sum(w['diagnostics']['clips'] for w in workers.values())/(len(workers)*h))

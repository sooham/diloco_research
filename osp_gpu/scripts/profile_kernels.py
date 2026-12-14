"""Fixed-input CUDA kernel diagnostics, separate from four-rank training timings."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median
import time

import torch

from ..data import Stream
from ..device import autocast, setup
from ..models import make_model
from ..run import resolve
from ..utils import write
from ..worker import DDPObjective, FusedLMObjective
from .profile_four import plan


def cuda_breakdown(step):
    """One diagnostic backward pass. Profiler overhead is outside timing samples."""
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        step()
        torch.cuda.synchronize()
    return summarize_cuda_events(prof.events())


def summarize_cuda_events(events):
    """Count CUDA work once, excluding annotations that span the same operations."""
    kernels = Counter()
    calls = Counter()
    for event in events:
        if event.device_type != torch.autograd.DeviceType.CUDA:
            continue
        # Compiled graph ranges can also appear as CUDA events in Kineto.
        if getattr(event, 'is_user_annotation', False) or event.name.startswith('## Call CompiledFxGraph'):
            continue
        kernels[event.name] += event.self_device_time_total
        calls[event.name] += 1
    return dict(total_kernel_us=sum(kernels.values()), launches=sum(calls.values()),
                top=[dict(name=k, us=v, count=calls[k]) for k, v in kernels.most_common(20)])


def measure(model, objective, cfg, inputs, trace):
    def step():
        model.zero_grad(set_to_none=True)
        with autocast(cfg, 'cuda:0'):
            loss = objective(*inputs)
        loss.backward()
        return loss

    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for _ in range(3):
        loss = step()
    torch.cuda.synchronize()
    startup = time.perf_counter() - start
    events = [torch.cuda.Event(enable_timing=True) for _ in range(10)]
    events[0].record()
    for event in events[1:]:
        loss = step()
        event.record()
    torch.cuda.synchronize()
    times = [a.elapsed_time(b) for a, b in zip(events, events[1:])]
    result = dict(ms=times, median_ms=median(times), warmup_seconds=startup, loss=loss.item(),
                  peak_allocated=torch.cuda.max_memory_allocated())
    if trace:
        result['profile'] = cuda_breakdown(step)
    return result


@torch.no_grad()
def compare_gradients(model, reference):
    # Keep the reference on CPU so timing and peak VRAM exclude a second model.
    terms = []
    for p, ref in zip(model.parameters(), reference, strict=True):
        base = ref.to(p.device)
        terms.append(torch.stack(((p.grad - base).norm(), base.norm())))
    error, baseline = torch.stack(terms).norm(dim=0)
    return (error / baseline).item()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--scale', choices=('150M', '400M'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--trace', action='store_true')
    parser.add_argument('--microbatch', type=int, default=8)
    parser.add_argument('--variants', nargs='+', choices=('stock', 'fused', 'compiled'),
                        default=['stock', 'fused', 'compiled'])
    args = parser.parse_args()
    if args.output.exists():
        parser.error('use a fresh output file')
    spec, cfg, _ = resolve(plan(args.cache, args.scale, 'R', 'stock', args.microbatch))
    setup('cuda:0', cfg['attention_backend'])
    stream = Stream.from_config(cfg, spec['data_root'])
    inputs = tuple(x[:args.microbatch].to('cuda:0') for x in stream.batch_for(0, 0))
    model = make_model(cfg['model'], seed=cfg['seed'], device='cuda:0')
    result = dict(model=cfg['model'], device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  batch=args.microbatch, data_hash=stream.manifest['hash'], timings={})
    reference = None
    for variant in args.variants:
        objective = DDPObjective(model) if variant == 'stock' else FusedLMObjective(model, variant == 'compiled')
        stats = measure(model, objective, cfg, inputs, args.trace)
        if variant == 'stock':
            reference = [p.grad.cpu() for p in model.parameters()]
        elif reference is not None:
            stats['relative_gradient_error'] = compare_gradients(model, reference)
        result['timings'][variant] = stats
        write(args.output, result)
        print(variant, json.dumps({k: v for k, v in stats.items() if k != 'profile'}), flush=True)


if __name__ == '__main__':
    main()

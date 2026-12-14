"""Time full-model parameter and AdamW checks, including host synchronization."""
import json
import statistics
import time

import torch

from osp_gpu.device import setup
from osp_gpu.run import resolve
from osp_gpu.scripts.profile_four import plan
from osp_gpu.state import check_finite


def original(values, message):
    # Reference from 6073641, osp_gpu/state.py.
    flags = {}
    for value in values:
        if value is None:
            raise ValueError(message)
        flags.setdefault(value.device, []).append(torch.isfinite(value).all())
    for group in flags.values():
        if not torch.stack(group).all():
            raise ValueError(message)


def profile(scale):
    cfg = resolve(plan('/no/data', scale, 'R', 'stock'))[1]
    parameters = [torch.rand(shape, device='cuda') for shape in cfg['shapes'].values()]
    state = [t for p in parameters for t in (torch.tensor(1.), torch.rand_like(p), torch.rand_like(p))]
    samples = {fn.__name__: [] for fn in (original, check_finite)}
    for i in range(24):
        order = (original, check_finite) if i % 2 else (check_finite, original)
        for fn in order:
            torch.cuda.synchronize()
            start = time.monotonic()
            fn(parameters, 'parameter')
            fn(state, 'optimizer')
            elapsed_ms = (time.monotonic() - start) * 1000
            if i >= 4:
                samples[fn.__name__].append(elapsed_ms)
    for p in (parameters[0], max(parameters, key=torch.numel), state[0], state[1]):
        for value in (float('inf'), -float('inf'), float('nan')):
            p.view(-1)[-1] = value
            for fn in (original, check_finite):
                try:
                    fn([p], 'invalid')
                except ValueError:
                    continue
                raise AssertionError('nonfinite value missed')
            p.view(-1)[-1] = 0.
    return {k: dict(ms=v, median_ms=statistics.median(v)) for k, v in samples.items()}


if __name__ == '__main__':
    setup('cuda:0', 'flash')
    torch.manual_seed(7)
    print(json.dumps({scale: profile(scale) for scale in ('150M', '400M')}))

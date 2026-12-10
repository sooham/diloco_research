"""Two training paths: averaged gradients (R/O), or local updates (D/C/A)."""
import time
import torch
from torch.nn import functional as F
from .device import synchronize
from .optim import schedule
from .state import finite


def local_steps(worker, stream, step, count):
    """R/O leave gradients ready for reduction; D/C/A take local AdamW steps."""
    cfg = worker.cfg
    if count != cfg['H']:
        raise ValueError('local interval differs from the resolved plan')
    start = time.monotonic()
    losses, norms = {}, {}

    def record(summary, value):
        summary['count'] = summary.get('count', 0) + 1
        summary['sum'] = summary.get('sum', 0.0) + value
        summary['min'] = min(summary.get('min', value), value)
        summary['max'] = max(summary.get('max', value), value)
        summary['last'] = value
    for _ in range(count):
        x, y = (tensor.to(worker.device) for tensor in stream.batch_for(step, worker.worker_id))
        worker.opt.zero_grad(set_to_none=True)
        for group in worker.opt.param_groups:
            group['lr'] = schedule(cfg['lr'], step, cfg['compute_schedule'], cfg['lr_schedule'])
        logits = worker.model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        if not torch.isfinite(loss):
            raise ValueError('nonfinite loss')
        loss.backward()
        record(losses, loss.item())
        if cfg['local_updates']:
            threshold = cfg['grad_clip_norm']
            norm = torch.nn.utils.clip_grad_norm_(worker.model.parameters(),
                float('inf') if threshold is None else threshold, foreach=False, error_if_nonfinite=True)
            record(norms, norm.item())
            worker.clipped += int(threshold is not None and norm > threshold)
            worker.opt.step()
            worker.opt.zero_grad(set_to_none=True)
            finite(worker)
        step += 1
    synchronize(worker.device)
    # Summaries keep command frames bounded even for very large H.
    for summary in (losses, norms):
        if summary:
            summary['mean'] = summary.pop('sum') / summary['count']
    return {'losses': losses, 'norms': norms or None, 'seconds': time.monotonic() - start, 'step': step}


@torch.no_grad()
def synchronize_round(worker, transport):
    """Prepare updated weights; the coordinator must release them before use.

    R/O average first, clip the unique global gradient, then apply AdamW.
    D/C average reference-minus-local changes and apply Nesterov from reference.
    A uses the same subtraction convention with eta=1, mu=0. Inner moments are
    retained in every local-update arm and never sent to other workers.
    """
    cfg = worker.cfg
    next_momentum, squares = {}, {}
    for name, holders in cfg['holders'].items():
        if worker.worker_id not in holders:
            continue
        parameter = worker.params[name]
        value = worker.x[name] - parameter if cfg['local_updates'] else parameter.grad
        if value is None or not torch.isfinite(value).all():
            raise ValueError('missing or nonfinite synchronization input')
        mean = transport.mean(name, value, 'DELTA' if cfg['local_updates'] else 'GRAD')
        if cfg['local_updates']:
            if cfg['outer_momentum']:
                momentum = cfg['mu'] * worker.b[name] + mean
                parameter.copy_(worker.x[name] - cfg['eta'] * (mean + cfg['mu'] * momentum))
                next_momentum[name] = momentum
            else:
                parameter.copy_(worker.x[name] - mean)
        elif worker.worker_id == holders[0]:
            squares[name] = mean.double().square().sum().item()
    if not cfg['local_updates']:
        clipping = transport.clipping_factor(squares)
        for parameter in worker.params.values():
            parameter.grad.mul_(clipping['factor'])
        worker.clipped += int(cfg['grad_clip_norm'] is not None and clipping['norm'] > cfg['grad_clip_norm'])
        worker.opt.step()
        worker.opt.zero_grad(set_to_none=True)
    finite(worker)
    if any(not torch.isfinite(value).all() for value in next_momentum.values()):
        raise ValueError('nonfinite outer momentum')
    return next_momentum

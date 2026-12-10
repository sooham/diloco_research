"""Two training paths: averaged gradients (R/O), or local updates (D/C/A)."""
import time
from contextlib import nullcontext
import torch
from torch.nn import functional as F
from .device import synchronize, autocast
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
        x, y = stream.batch_for(step, worker.worker_id)
        worker.opt.zero_grad(set_to_none=True)
        for group in worker.opt.param_groups:
            group['lr'] = schedule(cfg['lr'], step, cfg['compute_schedule'], cfg['lr_schedule'])
        model = getattr(worker, 'training_model', worker.model)
        microbatch = cfg['microbatch_size']
        loss_sum = 0.0
        for start_index in range(0, len(x), microbatch):
            end_index = min(start_index + microbatch, len(x))
            # no_sync must enclose BOTH forward and backward. Only the final
            # microbatch averages accumulated gradients across DDP ranks.
            context = model.no_sync() if cfg['gradient_backend'] == 'ddp' and end_index < len(x) else nullcontext()
            with context, autocast(cfg, worker.device):
                inputs = x[start_index:end_index].to(worker.device)
                targets = y[start_index:end_index].to(worker.device)
                logits = model(inputs)
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
                weighted_loss = loss * ((end_index - start_index) / len(x))
            if not torch.isfinite(loss):
                raise ValueError('nonfinite loss')
            weighted_loss.backward()
            loss_sum += weighted_loss.item()
            del logits, loss, weighted_loss, inputs, targets
        record(losses, loss_sum)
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
        # Native DDP has already averaged accumulated gradients in backward.
        mean = value if cfg['gradient_backend'] == 'ddp' else transport.mean(
            name, value, 'DELTA' if cfg['local_updates'] else 'GRAD')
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

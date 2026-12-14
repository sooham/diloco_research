"""Two training paths: averaged gradients (R/O), or local updates (D/C/A)."""
import math
import time
from contextlib import nullcontext
import torch
from torch.nn import functional as F
from .device import autocast
from .optim import schedule
from .state import finite, check_finite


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
        # Transfer the batch once. Forward/backward still use microbatch-sized slices.
        x = x.to(worker.device, non_blocking=True)
        y = y.to(worker.device, non_blocking=True)
        worker.opt.zero_grad(set_to_none=True)
        for group in worker.opt.param_groups:
            group['lr'] = schedule(cfg['lr'], step, cfg['compute_schedule'], cfg['lr_schedule'])
        model = getattr(worker, 'training_model', worker.model)
        microbatch = cfg['microbatch_size']
        # Match the previous ordered Python (double) sum without retaining graphs.
        loss_sum = torch.zeros((), dtype=torch.float64, device=worker.device)
        for start_index in range(0, len(x), microbatch):
            end_index = min(start_index + microbatch, len(x))
            # no_sync must enclose BOTH forward and backward. Only the final
            # microbatch averages accumulated gradients across DDP ranks.
            context = model.no_sync() if cfg['gradient_backend'] == 'ddp' and end_index < len(x) else nullcontext()
            with context, autocast(cfg, worker.device):
                targets = y[start_index:end_index]
                if cfg.get('compile_ddp') or cfg.get('fused_ce') or cfg.get('compile_local'):
                    logits = None  # The compiled or fused objective returns only the scalar loss.
                    loss = model(x[start_index:end_index], targets)
                else:
                    logits = model(x[start_index:end_index])
                    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
                weighted_loss = loss * ((end_index - start_index) / len(x))
            weighted_loss.backward()
            loss_sum.add_(weighted_loss.detach())
            del logits, loss, weighted_loss, targets
        del x, y
        # Every weight is positive, so any NaN/Inf poisons the total. Check it
        # before AdamW or reporting the local step complete. DDP's last
        # backward still synchronizes the accumulated gradient buckets.
        if cfg['local_updates']:
            threshold = cfg['grad_clip_norm'] if cfg['grad_clip_norm'] is not None else float('inf')
            norm = torch.nn.utils.clip_grad_norm_(worker.model.parameters(),
                threshold, foreach=False, error_if_nonfinite=False)
            # Read loss, norm and the original dtype's threshold comparison together.
            loss_value, norm_value, was_clipped = torch.stack((loss_sum, norm, norm > threshold)).tolist()
        else:
            loss_value = loss_sum.item()
        if not math.isfinite(loss_value):
            raise ValueError('nonfinite loss')
        record(losses, loss_value)
        if cfg['local_updates']:
            if not math.isfinite(norm_value):
                raise ValueError('nonfinite gradient norm')
            record(norms, norm_value)
            worker.clipped += int(was_clipped)
            worker.opt.step()
            worker.opt.zero_grad(set_to_none=True)
            finite(worker)
        step += 1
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
    diagnostics = cfg.get('research_metrics')
    if diagnostics:
        from .diagnostics import Changes
        changes = Changes()
        worker.sync_norm = None

    def contribution(name):
        parameter = worker.params[name]
        return worker.x[name] - parameter if cfg['local_updates'] else parameter.grad

    # Validate before sending. Recompute deltas on demand to avoid retaining
    # another model-sized buffer solely for this check.
    check_finite((contribution(name) for name in worker.params),
                 'missing or nonfinite synchronization input')
    for name, holders in cfg['holders'].items():
        if worker.worker_id not in holders:
            continue
        parameter = worker.params[name]
        value = contribution(name)
        if diagnostics and cfg['local_updates']:
            # transport.mean overwrites its input in place.
            changes.record(name, 'delta', value)
            changes.record(name, 'reference', worker.x[name])
        # Native DDP has already averaged accumulated gradients in backward.
        mean = value if cfg['gradient_backend'] == 'ddp' else transport.mean(
            name, value, 'DELTA' if cfg['local_updates'] else 'GRAD')
        if cfg['local_updates']:
            if cfg['outer_momentum']:
                momentum = cfg['mu'] * worker.b[name] + mean
                parameter.copy_(worker.x[name] - cfg['eta'] * (mean + cfg['mu'] * momentum))
                next_momentum[name] = momentum
                if diagnostics:
                    changes.record(name, 'mean_delta', mean)
                    changes.record(name, 'momentum', momentum)
                    changes.record(name, 'update', worker.x[name] - parameter)
            else:
                parameter.copy_(worker.x[name] - mean)
        elif worker.worker_id == holders[0]:
            squares[name] = mean.double().square().sum()
    if not cfg['local_updates']:
        clipping = transport.clipping_factor(squares)
        if diagnostics:
            worker.sync_norm = clipping['norm']
        for parameter in worker.params.values():
            parameter.grad.mul_(clipping['factor'])
        worker.clipped += int(cfg['grad_clip_norm'] is not None and clipping['norm'] > cfg['grad_clip_norm'])
        worker.opt.step()
        worker.opt.zero_grad(set_to_none=True)
    finite(worker)
    check_finite(next_momentum.values(), 'nonfinite outer momentum')
    if diagnostics:
        worker.changes = changes.export()
    return next_momentum

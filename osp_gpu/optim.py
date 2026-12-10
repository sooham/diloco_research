"""Dictionary-configured AdamW, learning-rate schedules, and clipping.

The defaults reproduce the original arithmetic. Optimizer moments remain local;
D/C outer updates use the separately configured Nesterov learning rate/momentum.
"""
import copy
import math
import torch
from .models import parameter_map


def _options(options, defaults, label):
    if options is not None and not isinstance(options, dict):
        raise ValueError(label + ' must be a dictionary')
    options = {} if options is None else options
    if set(options) - set(defaults):
        raise ValueError('unknown ' + label + ' keys: ' + str(sorted(set(options) - set(defaults))))
    return {**defaults, **options}


def _number(value, label, *, minimum=0, strict=False, maximum=None):
    if (type(value) not in (int, float) or not math.isfinite(value)
            or (value <= minimum if strict else value < minimum)
            or (maximum is not None and value > maximum)):
        raise ValueError('invalid ' + label)


def optimizer_config(options=None):
    """AdamW hyperparameters; matrix and vector decay are separate groups."""
    cfg = _options(options, {'type': 'adamw', 'betas': [.9, .95], 'eps': 1e-8,
                             'weight_decay': .1, 'vector_weight_decay': 0.0}, 'optimizer')
    if cfg['type'] != 'adamw':
        raise ValueError('only the AdamW inner optimizer is supported')
    betas = cfg['betas']
    if not isinstance(betas, (list, tuple)) or len(betas) != 2:
        raise ValueError('optimizer.betas must have two values')
    for beta in betas:
        _number(beta, 'optimizer beta', maximum=1)
        if beta == 1:
            raise ValueError('optimizer betas must be below one')
    cfg['betas'] = list(betas)
    _number(cfg['eps'], 'optimizer.eps', strict=True)
    _number(cfg['weight_decay'], 'optimizer.weight_decay')
    _number(cfg['vector_weight_decay'], 'optimizer.vector_weight_decay')
    return cfg


def lr_schedule_config(options=None):
    """decay_steps is the completed-update endpoint, including warmup."""
    cfg = _options(options, {'type': 'cosine', 'warmup_steps': 128,
                             'decay_steps': 2048, 'min_lr_ratio': .1}, 'lr_schedule')
    if cfg['type'] not in ('cosine', 'linear', 'constant'):
        raise ValueError('lr_schedule.type must be cosine, linear, or constant')
    for key in ('warmup_steps', 'decay_steps'):
        if type(cfg[key]) is not int or cfg[key] < 0:
            raise ValueError('lr_schedule.' + key + ' must be a nonnegative integer')
    if cfg['decay_steps'] <= cfg['warmup_steps']:
        raise ValueError('decay_steps must exceed warmup_steps')
    _number(cfg['min_lr_ratio'], 'lr_schedule.min_lr_ratio', maximum=1)
    return cfg


def outer_optimizer_config(options, family):
    """D/C expose Nesterov settings; A retains exact endpoint averaging."""
    if family in ('R', 'O'):
        if options is not None:
            raise ValueError('R/O have no outer optimizer; set outer_optimizer to null')
        return None
    defaults = ({'type': 'average', 'lr': 1.0, 'momentum': 0.0} if family == 'A' else
                {'type': 'nesterov', 'lr': .7, 'momentum': .9})
    cfg = _options(options, defaults, 'outer_optimizer')
    if cfg['type'] != defaults['type']:
        raise ValueError('outer optimizer type does not match experiment family')
    _number(cfg['lr'], 'outer_optimizer.lr', strict=True)
    _number(cfg['momentum'], 'outer_optimizer.momentum', maximum=1)
    if cfg['momentum'] == 1:
        raise ValueError('outer momentum must be below one')
    if family == 'A' and cfg != defaults:
        raise ValueError('A requires endpoint averaging: outer lr=1 and momentum=0')
    return cfg


def optimizer(model, lr, config=None):
    cfg = optimizer_config(config)
    parameters = parameter_map(model)
    groups = [
        {'params': [p for p in parameters.values() if p.ndim >= 2], 'weight_decay': cfg['weight_decay']},
        {'params': [p for p in parameters.values() if p.ndim < 2], 'weight_decay': cfg['vector_weight_decay']},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=tuple(cfg['betas']), eps=cfg['eps'], foreach=False, fused=False)


def schedule(peak, step, compute=None, config=None):
    """LR for a zero-based local update; optional compute progress uses its budget.

    Warmup rises from peak/warmup_steps to peak. Cosine/linear decay then reaches
    peak*min_lr_ratio at decay_steps and holds that floor. Constant holds peak
    after warmup. With compute_schedule, decay_steps units span the compute budget.
    """
    cfg = lr_schedule_config(config)
    _number(peak, 'peak learning rate', strict=True)
    if type(step) is not int or step < 0:
        raise ValueError('step must be a nonnegative integer')
    end, warmup = cfg['decay_steps'], cfg['warmup_steps']
    completed = step + 1
    if compute is not None:
        completed = completed * compute['per_step'] * end / compute['budget']
    completed = min(completed, end)
    if warmup and completed <= warmup:
        return peak * completed / warmup
    if cfg['type'] == 'constant':
        return peak
    progress = (completed - warmup) / (end - warmup)
    ratio = cfg['min_lr_ratio']
    if cfg['type'] == 'linear':
        return peak * (ratio + (1 - ratio) * (1 - progress))
    return peak * (ratio + (1 - ratio) * .5 * (1 + math.cos(math.pi * (completed - warmup) / (end - warmup))))


def clipping_info(norm, max_norm=1.0):
    """Share one scalar clipping rule between socket and NCCL reductions."""
    _number(norm, 'gradient norm')
    if max_norm is not None:
        _number(max_norm, 'grad_clip_norm', strict=True)
    factor = 1.0 if max_norm is None else min(1.0, max_norm / (norm + 1e-6))
    return {'norm': norm, 'factor': factor}


def validate_optimizer(worker, saved, step):
    expected = copy.deepcopy(worker.expected_groups)
    for group in expected:
        group['lr'] = schedule(worker.cfg['lr'], step - 1, worker.cfg['compute_schedule'], worker.cfg['lr_schedule']) if step else worker.cfg['lr']
    if saved['param_groups'] != expected:
        raise ValueError('optimizer groups or parameter association changed')
    indices = {i for group in expected for i in group['params']}
    if set(saved['state']) != (indices if step else set()):
        raise ValueError('missing or unexpected optimizer state')
    parameters = [p for group in worker.opt.param_groups for p in group['params']]
    for i, parameter in enumerate(parameters):
        if not step:
            continue
        state = saved['state'][i]
        if set(state) != {'step', 'exp_avg', 'exp_avg_sq'}:
            raise ValueError('unexpected Adam state fields')
        if state['step'].shape != torch.Size([]) or state['step'].dtype != torch.float32 or state['step'].item() != step:
            raise ValueError('invalid Adam counter')
        for key in ('exp_avg', 'exp_avg_sq'):
            if state[key].shape != parameter.shape or state[key].dtype != torch.float32:
                raise ValueError('invalid Adam moment shape or dtype')

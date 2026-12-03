"""Native AdamW and the historical compute-normalized learning-rate schedule."""
import copy
import math
import torch
from .models import parameter_map


def optimizer(model, lr):
    parameters = parameter_map(model)
    groups = [
        {'params': [p for p in parameters.values() if p.ndim >= 2], 'weight_decay': .1},
        {'params': [p for p in parameters.values() if p.ndim < 2], 'weight_decay': 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=(.9, .95), eps=1e-8, foreach=False, fused=False)


def schedule(peak, step, compute=None):
    completed = step + 1
    if compute is not None:
        completed = min(2048, completed * compute['per_step'] * 2048 / compute['budget'])
    # Continue at the floor, never restart the cosine after the nominal budget.
    completed = min(completed, 2048)
    if completed <= 128:
        return peak * completed / 128
    return peak * (.1 + .9 * .5 * (1 + math.cos(math.pi * (completed - 128) / 1920)))


def validate_optimizer(worker, saved, step):
    expected = copy.deepcopy(worker.expected_groups)
    for group in expected:
        group['lr'] = schedule(worker.cfg['lr'], step - 1, worker.cfg['compute_schedule']) if step else worker.cfg['lr']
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

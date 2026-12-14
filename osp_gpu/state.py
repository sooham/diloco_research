"""Owned worker state and invariants at a fully released round boundary."""
import copy
import torch
from .models import make_model, parameter_map
from .optim import optimizer, validate_optimizer
from .utils import tensor_hash


class Worker:
    def __init__(self, cfg, worker_id):
        self.cfg, self.worker_id = cfg, worker_id
        self.device = cfg['devices'][worker_id]
        self.model = make_model(cfg['model'], worker_id, cfg['coverage'], cfg['seed'], device=self.device,
                                num_workers=cfg['num_workers'], block_holders=cfg['block_holders'])
        self.params = parameter_map(self.model)
        self.opt = optimizer(self.model, cfg['lr'], cfg['optimizer'])
        self.expected_groups = copy.deepcopy(self.opt.state_dict()['param_groups'])
        self.x = {n: p.detach().clone() for n, p in self.params.items()} if cfg['local_updates'] else {}
        self.b = {n: torch.zeros_like(p) for n, p in self.params.items()} if cfg['outer_momentum'] else {}
        self.clipped = 0

    @torch.no_grad()
    def release(self, next_momentum):
        for name, reference in self.x.items():
            reference.copy_(self.params[name])
        for name, momentum in self.b.items():
            momentum.copy_(next_momentum[name])


@torch.no_grad()
def check_finite(values, message):
    """Reject missing/invalid state, reading one flag per device."""
    summaries, flags = {}, {}
    for value in values:
        if value is None:
            raise ValueError(message)
        if value.dtype == torch.float32 and value.ndim == 0:
            # Adam's CPU step counters can all be checked together.
            summaries.setdefault(value.device, []).append(value)
        elif value.is_cuda and value.dtype == torch.float32 and value.numel():
            # aminmax propagates NaNs. Either infinity also survives in an
            # extremum. Stream one tensor at a time so temporary DiLoCo deltas
            # can be released without allocating model-sized boolean masks.
            summaries.setdefault(value.device, []).extend(torch.aminmax(value))
        else:
            flags.setdefault(value.device, []).append(torch.isfinite(value).all())
    for device, group in summaries.items():
        flags.setdefault(device, []).append(torch.isfinite(torch.stack(group)).all())
    for group in flags.values():
        valid = group[0] if len(group) == 1 else torch.stack(group).all()
        if not valid:
            raise ValueError(message)


def finite(worker):
    check_finite(worker.params.values(), 'nonfinite parameter')
    check_finite((value for parameter in worker.params.values()
                  for value in worker.opt.state.get(parameter, {}).values()), 'nonfinite optimizer state')


def state_hash(worker):
    """Full-state fingerprint for checkpoints and explicit diagnostics only."""
    return {name: {'w': tensor_hash(parameter),
                   'x': tensor_hash(worker.x[name]) if worker.x else None,
                   'b': tensor_hash(worker.b[name]) if worker.b else None,
                   'adam': {key: tensor_hash(value) for key, value in worker.opt.state.get(parameter, {}).items()}}
            for name, parameter in worker.params.items()}


def inventory(worker):
    groups = {'parameters': worker.params.values(), 'reference': worker.x.values(),
              'outer_momentum': worker.b.values(),
              'adam': [v for state in worker.opt.state.values() for v in state.values()],
              'gradients': [p.grad for p in worker.params.values() if p.grad is not None]}
    return {name: sum(t.numel() * t.element_size() for t in tensors) for name, tensors in groups.items()}


def validate(worker, step):
    cfg = worker.cfg
    owned = {n for n, hs in cfg['holders'].items() if worker.worker_id in hs}
    if set(worker.params) != owned or set(worker.x) != (owned if cfg['local_updates'] else set()):
        raise ValueError('parameter/reference ownership mismatch')
    if set(worker.b) != (owned if cfg['outer_momentum'] else set()):
        raise ValueError('momentum ownership mismatch')
    if cfg['kind'] == 'lm' and worker.model.head.weight is not worker.model.embedding.weight:
        raise ValueError('embedding/head alias lost')
    validate_optimizer(worker, worker.opt.state_dict(), step)
    parameters = [p for group in worker.opt.param_groups for p in group['params']]
    if len(parameters) != len(owned) or {id(p) for p in parameters} != {id(p) for p in worker.params.values()}:
        raise ValueError('optimizer parameter identity mismatch')
    if set(worker.opt.state) != (set(worker.params.values()) if step else set()):
        raise ValueError('optimizer state ownership mismatch')
    finite(worker)
    check_finite(worker.b.values(), 'nonfinite outer momentum')
    reference_checks = []
    for name, parameter in worker.params.items():
        if list(parameter.shape) != cfg['shapes'][name] or parameter.dtype != torch.float32:
            raise ValueError('parameter shape or dtype mismatch')
        if parameter.device != torch.device(worker.device):
            raise ValueError('parameter on wrong device')
        if worker.x:
            reference = worker.x[name]
            if parameter.data_ptr() == reference.data_ptr() or parameter.shape != reference.shape:
                raise ValueError('reference alias or unreleased parameter')
            reference_checks.append((parameter == reference).all())
        if step:
            state = worker.opt.state[parameter]
            if state['step'].device.type != 'cpu':
                raise ValueError('native Adam step counter must remain on CPU')
            if any(state[k].device != parameter.device for k in ('exp_avg', 'exp_avg_sq')):
                raise ValueError('Adam moment on wrong device')
    if reference_checks and not torch.stack(reference_checks).all():
        raise ValueError('reference alias or unreleased parameter')

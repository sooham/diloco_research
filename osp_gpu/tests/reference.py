"""Small independent sequential oracle used only by opt-in model tests.

Uses the pre-refactor model for historical dimensions, the configured model for
new dimensions, and independently spells out both training recurrences.
It does not call the new worker, policy, transport, or coordinator code.
"""
from hashlib import sha256
import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace
import torch
from torch.nn import functional as F
from osp_gpu.data import Stream
from osp_gpu.optim import schedule
from osp_gpu.models import make_model, model_config
from osp_gpu.ownership import assignment_for
from osp_gpu.state import state_hash
from osp_gpu.utils import canonical

spec = importlib.util.spec_from_file_location('original_gpu_models', Path(__file__).parent / 'fixtures/original_models.py')
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)


class Reference:
    def __init__(self, cfg):
        self.cfg, self.step, self.round = cfg, 0, 0
        self.stream = Stream.from_config(cfg)
        self.workers = []
        for rank in range(cfg['num_workers']):
            legacy = (cfg['num_workers'] == 4 and cfg['model'] == model_config('residual') and
                      cfg['block_holders'] == assignment_for(6, 4, cfg['coverage']))
            model = (original.make_model('residual', rank, cfg['coverage'], cfg['seed']) if legacy else
                     make_model(cfg['model'], rank, cfg['coverage'], cfg['seed'],
                                num_workers=cfg['num_workers'], block_holders=cfg['block_holders']))
            params = dict(sorted(model.named_parameters()))
            groups = [{'params': [p for p in params.values() if p.ndim >= 2], 'weight_decay': cfg['optimizer']['weight_decay']},
                      {'params': [p for p in params.values() if p.ndim < 2], 'weight_decay': cfg['optimizer']['vector_weight_decay']}]
            opt = torch.optim.AdamW(groups, lr=cfg['lr'], betas=tuple(cfg['optimizer']['betas']), eps=cfg['optimizer']['eps'], foreach=False, fused=False)
            self.workers.append(SimpleNamespace(model=model, params=params, opt=opt,
                x={n: p.detach().clone() for n, p in params.items()} if cfg['local_updates'] else {},
                b={n: torch.zeros_like(p) for n, p in params.items()} if cfg['outer_momentum'] else {}))

    def advance(self):
        cfg = self.cfg
        for _ in range(cfg['H']):
            for rank, worker in enumerate(self.workers):
                x, y = self.stream.batch_for(self.step, rank)
                worker.opt.zero_grad(set_to_none=True)
                for group in worker.opt.param_groups:
                    group['lr'] = schedule(cfg['lr'], self.step, cfg['compute_schedule'], cfg['lr_schedule'])
                F.cross_entropy(worker.model(x), y).backward()
                if cfg['local_updates']:
                    torch.nn.utils.clip_grad_norm_(worker.model.parameters(),
                        float('inf') if cfg['grad_clip_norm'] is None else cfg['grad_clip_norm'], foreach=False)
                    worker.opt.step()
            if not cfg['local_updates']:
                means = {}
                for name, holders in cfg['holders'].items():
                    value = self.workers[holders[0]].params[name].grad.clone()
                    for rank in holders[1:]:
                        value.add_(self.workers[rank].params[name].grad)
                    means[name] = value / len(holders)
                norm = math.sqrt(sum(value.double().square().sum().item() for value in means.values()))
                for worker in self.workers:
                    for name, parameter in worker.params.items():
                        factor = 1. if cfg['grad_clip_norm'] is None else min(1., cfg['grad_clip_norm'] / (norm + 1e-6))
                        parameter.grad.copy_(means[name] * factor)
                    worker.opt.step()
            self.step += 1
        if cfg['local_updates']:
            with torch.no_grad():
                for name, holders in cfg['holders'].items():
                    first = self.workers[holders[0]]
                    delta = first.x[name] - first.params[name]
                    for rank in holders[1:]:
                        worker = self.workers[rank]
                        delta.add_(worker.x[name] - worker.params[name])
                    delta.div_(len(holders))
                    for rank in holders:
                        worker = self.workers[rank]
                        if cfg['outer_momentum']:
                            momentum = cfg['mu'] * worker.b[name] + delta
                            candidate = worker.x[name] - cfg['eta'] * (delta + cfg['mu'] * momentum)
                            worker.b[name].copy_(momentum)
                        else:
                            candidate = worker.x[name] - delta
                        worker.params[name].copy_(candidate)
                        worker.x[name].copy_(candidate)
        self.round += 1

    def state_hash(self):
        return sha256(canonical({'step': self.step, 'round': self.round,
                                 'states': [state_hash(worker) for worker in self.workers]})).hexdigest()

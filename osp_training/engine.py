"""Deterministic sequential CPU reference for full and owned-only training."""
from hashlib import sha256
import json
import copy
import math
import os
from pathlib import Path
import platform
import random
import sys
import torch
from torch.nn import functional as F
from .models import make_model, parameter_map


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def tensor_hash(tensor):
    return sha256(tensor.detach().contiguous().numpy().tobytes()).hexdigest()


def provenance():
    root = Path(__file__).resolve().parents[1]
    paths = sorted((root / 'osp_training').glob('*.py')) + sorted((root / 'osp_diloco').glob('*.py')) + [root / 'research/phase4/requirements.lock']
    return {'python': platform.python_version(), 'torch': str(torch.__version__),
            'torch_git': torch.version.git_version, 'platform': platform.platform(),
            'threads': torch.get_num_threads(), 'deterministic': torch.are_deterministic_algorithms_enabled(),
            'sources': {str(p.relative_to(root)): sha256(p.read_bytes()).hexdigest() for p in paths}}


def optimizer(model, lr):
    params = parameter_map(model)
    groups = [{'params': [p for n, p in params.items() if p.ndim >= 2], 'weight_decay': .1},
              {'params': [p for n, p in params.items() if p.ndim < 2], 'weight_decay': 0.0}]
    return torch.optim.AdamW(groups, lr=lr, betas=(.9, .95), eps=1e-8, foreach=False, fused=False)


def schedule(peak, step, compute=None):
    """Zero-based next step: first update peak/128; update 2048 reaches .1 peak."""
    completed = step + 1
    if compute is not None:
        if (set(compute) != {'budget', 'per_step'}
                or any(type(v) is not int or v <= 0 for v in compute.values())):
            raise ValueError('invalid compute schedule')
        # Express cumulative training FLOPs in equivalent original schedule steps.
        # The default path and a full-model 2048-step budget remain bit-identical.
        completed = min(2048, completed * compute['per_step'] * 2048 / compute['budget'])
    if completed <= 128:
        return peak * completed / 128
    return peak * (.1 + .9 * .5 * (1 + math.cos(math.pi * (completed - 128) / (2048 - 128))))


class Worker:
    def __init__(self, kind, arm, i, seed, lr, coverage=None):
        coverage = (.5 if arm.startswith(('O', 'C', 'A')) else 1) if coverage is None else coverage
        self.model = make_model(kind, i, coverage, seed)
        self.params = parameter_map(self.model)
        self.opt = optimizer(self.model, lr)
        self.expected_groups = copy.deepcopy(self.opt.state_dict()['param_groups'])
        self.x = {n: p.detach().clone() for n, p in self.params.items()} if arm.startswith(('D', 'C', 'A')) else {}
        self.b = {n: torch.zeros_like(p) for n, p in self.params.items()} if self.x else {}
        self.clipped = 0


class Training:
    def __init__(self, kind='residual', arm='R', seed=0, lr=.001, coverage=None, compute_schedule=None):
        if arm not in ('R', 'O', 'D8', 'D32', 'C1', 'C8', 'C32', 'A32'):
            raise ValueError('unknown training arm')
        self.config = {'kind': kind, 'arm': arm, 'seed': seed, 'lr': lr}
        if coverage is not None: self.config['coverage'] = coverage
        if compute_schedule is not None:
            schedule(lr, 0, compute_schedule)
            self.config['compute_schedule'] = dict(compute_schedule)
        self.local_updates = arm.startswith(('D', 'C', 'A'))
        self.H = int(arm[1:]) if self.local_updates else 1
        self.eta, self.mu = (1., 0.) if arm == 'A32' else (.7, .9)
        self.workers = [Worker(kind, arm, i, seed, lr, coverage) for i in range(4)]
        names = sorted({n for w in self.workers for n in w.params})
        self.holders = {n: [i for i, w in enumerate(self.workers) if n in w.params] for n in names}
        self.step = self.round = 0
        self.phase = 'RELEASED'
        self.last_norm = None
        self.snapshot_count = 0
        self.release = self.boundary_hashes()
        self.validate_boundary()

    def boundary_hashes(self):
        out = {}
        for n, holders in self.holders.items():
            hashes = []
            for i in holders:
                w = self.workers[i]
                hashes.append({'x': tensor_hash(w.x[n] if w.x else w.params[n]),
                               'b': tensor_hash(w.b[n]) if w.b else None})
            if any(h != hashes[0] for h in hashes):
                raise ValueError('holder disagreement: ' + n)
            out[n] = hashes[0]
        return out

    def validate_boundary(self):
        if self.phase != 'RELEASED' or self.step != self.round * self.H or self.release != self.boundary_hashes():
            raise ValueError('incomplete or changed boundary')
        for i, w in enumerate(self.workers):
            expected = {n for n, holders in self.holders.items() if i in holders}
            if set(w.params) != expected or (w.x and (set(w.x) != expected or set(w.b) != expected)):
                raise ValueError('owned state mismatch')
            self.validate_optimizer(w, w.opt.state_dict())
            opt_params = [p for group in w.opt.param_groups for p in group['params']]
            if len(opt_params) != len(w.params) or {id(p) for p in opt_params} != {id(p) for p in w.params.values()}:
                raise ValueError('optimizer parameter identity mismatch')
            if set(w.opt.state) != (set(w.params.values()) if self.step else set()):
                raise ValueError('unexpected optimizer state')
            for n, p in w.params.items():
                if not torch.isfinite(p).all() or (w.x and (not torch.equal(p, w.x[n]) or p.data_ptr() == w.x[n].data_ptr())):
                    raise ValueError('invalid committed parameter')
                state = w.opt.state.get(p, {})
                if self.step:
                    if set(state) != {'step', 'exp_avg', 'exp_avg_sq'} or state['step'].item() != self.step:
                        raise ValueError('invalid Adam counter/state')
                    for key in ('exp_avg', 'exp_avg_sq'):
                        if state[key].shape != p.shape or state[key].dtype != torch.float32 or not torch.isfinite(state[key]).all():
                            raise ValueError('invalid Adam moments')
                elif state:
                    raise ValueError('unexpected initial Adam state')

    def validate_optimizer(self, w, saved):
        expected = copy.deepcopy(w.expected_groups)
        for group in expected:
            group['lr'] = schedule(self.config['lr'], self.step - 1, self.config.get('compute_schedule')) if self.step else self.config['lr']
        if saved['param_groups'] != expected:
            raise ValueError('optimizer group settings or parameter association changed')
        ids = {i for group in expected for i in group['params']}
        if set(saved['state']) != (ids if self.step else set()):
            raise ValueError('missing or extra optimizer state')
        ordered = [p for group in w.opt.param_groups for p in group['params']]
        for i, p in enumerate(ordered):
            if not self.step: continue
            state = saved['state'][i]
            if set(state) != {'step', 'exp_avg', 'exp_avg_sq'}:
                raise ValueError('unexpected Adam state fields')
            if state['step'].shape != torch.Size([]) or state['step'].dtype != torch.float32 or state['step'].item() != self.step:
                raise ValueError('invalid native Adam counter')
            for key in ('exp_avg', 'exp_avg_sq'):
                if state[key].shape != p.shape or state[key].dtype != torch.float32:
                    raise ValueError('invalid Adam tensor shape/dtype')

    @torch.no_grad()
    def reduce_gradients(self):
        # Each designated holder mutates its gradient buffer into the holder mean.
        squared = 0.0
        for n, holders in self.holders.items():
            mean = self.workers[holders[0]].params[n].grad
            for i in holders[1:]:
                mean.add_(self.workers[i].params[n].grad)
            mean.div_(len(holders))
            squared += mean.double().square().sum().item()
            for i in holders[1:]:
                self.workers[i].params[n].grad.copy_(mean)
        norm = math.sqrt(squared)
        if not math.isfinite(norm):
            raise ValueError('nonfinite gradient norm')
        factor = min(1.0, 1.0 / (norm + 1e-6))
        for w in self.workers:
            for p in w.params.values(): p.grad.mul_(factor)
            w.clipped += int(norm > 1)
        return norm

    def advance(self, batches):
        if self.phase not in ('RELEASED', 'LOCAL') or len(batches) != 4:
            raise ValueError('invalid step/worker batch count')
        self.phase = 'LOCAL'
        losses = []
        try:
            for w, (x, y) in zip(self.workers, batches):
                w.opt.zero_grad(set_to_none=True)
                for group in w.opt.param_groups:
                    group['lr'] = schedule(self.config['lr'], self.step, self.config.get('compute_schedule'))
                logits = w.model(x)
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
                if not torch.isfinite(loss): raise ValueError('nonfinite loss')
                loss.backward()
                losses.append(loss.item())
                if self.local_updates:
                    norm = torch.nn.utils.clip_grad_norm_(w.model.parameters(), 1, foreach=False, error_if_nonfinite=True)
                    w.clipped += int(norm > 1)
                    w.opt.step()
                    w.opt.zero_grad(set_to_none=True)
                    self._finite(w)
            if not self.local_updates:
                self.last_norm = self.reduce_gradients()
                for w in self.workers:
                    w.opt.step(); w.opt.zero_grad(set_to_none=True)
                    self._finite(w)
            self.step += 1
            if self.step % self.H == 0:
                if self.local_updates: self.outer()
                self.round += 1
                self.phase = 'RELEASED'
                self.release = self.boundary_hashes()
            return losses
        except BaseException:
            self.phase = 'FAILED'
            raise

    @staticmethod
    def _finite(w):
        for p in w.params.values():
            if not torch.isfinite(p).all(): raise ValueError('nonfinite weight')
            if any(not torch.isfinite(v).all() for v in w.opt.state[p].values()):
                raise ValueError('nonfinite Adam state')

    @torch.no_grad()
    def outer(self):
        # Holder order and native FP32 operations also define the IPC reference.
        next_b = [{} for _ in self.workers]
        for n, holders in self.holders.items():
            first = self.workers[holders[0]]
            mean = first.x[n] - first.params[n]
            for i in holders[1:]:
                w = self.workers[i]
                mean.add_(w.x[n] - w.params[n])
            mean.div_(len(holders))
            for i in holders:
                w = self.workers[i]
                next_b[i][n] = w.b[n] * self.mu + mean
                w.params[n].copy_(w.x[n] - self.eta * (mean + self.mu * next_b[i][n]))
                if not torch.isfinite(w.params[n]).all() or not torch.isfinite(next_b[i][n]).all():
                    raise ValueError('nonfinite outer state')
        for i, w in enumerate(self.workers):
            for n, p in w.params.items():
                w.x[n].copy_(p)
                w.b[n].copy_(next_b[i][n])

    @torch.no_grad()
    def assemble(self):
        self.validate_boundary()
        full = make_model(self.config['kind'], 0, 1, self.config['seed'])
        for n, p in parameter_map(full).items():
            w = self.workers[self.holders[n][0]]
            source = w.x[n] if w.x else w.params[n]
            if tensor_hash(source) != self.release[n]['x']: raise ValueError('snapshot corruption')
            p.copy_(source)
        self.snapshot_count += 1
        return full.eval()

    def inventory(self):
        result = []
        for w in self.workers:
            groups = {'parameters': list(w.params.values()), 'reference': list(w.x.values()),
                      'outer_momentum': list(w.b.values()),
                      'adam': [v for p in w.params.values() for v in w.opt.state.get(p, {}).values()],
                      'gradients': [p.grad for p in w.params.values() if p.grad is not None]}
            result.append({key: sum(t.numel() * t.element_size() for t in ts) for key, ts in groups.items()})
        return result

    def manifest(self):
        sizes = {n: self.workers[hs[0]].params[n].numel() for n, hs in self.holders.items()}
        p = sum(sizes.values())
        owned = [sum(p.numel() for p in w.params.values()) for w in self.workers]
        return {'config': self.config, 'runtime_source': provenance(), 'H': self.H,
                'dtype': 'float32', 'backend': 'cpu', 'execution': 'sequential logical workers',
                'shapes': {n: list(self.workers[hs[0]].params[n].shape) for n, hs in self.holders.items()},
                'aliases': {'head.weight': 'embedding.weight'} if self.config['kind'] == 'lm' else {},
                'holders': self.holders, 'reducers': {n: hs[0] for n, hs in self.holders.items()},
                'P': p, 'P_shared': sum(sizes[n] for n, hs in self.holders.items() if len(hs) == 4),
                'P_i': owned, 'q_i': [v / p for v in owned],
                'initialization': 'torch CPU normal(.0,.02), sha256 compact JSON [seed,name] first 64 bits; norms=1,bias=0',
                'optimizer': {'betas': [.9, .95], 'eps': 1e-8, 'matrix_decay': .1, 'other_decay': 0,
                              'clip': 1, 'foreach': False, 'fused': False, 'outer_eta': self.eta, 'outer_mu': self.mu},
                'schedule': ({'warmup_fraction': 1/16, 'final_fraction': .1, **self.config['compute_schedule']}
                             if 'compute_schedule' in self.config else {'warmup': 128, 'cosine_end': 2048, 'final_fraction': .1}),
                'training_payload_bytes_per_round': 8 * sum((len(self.holders[n]) - 1) * count for n, count in sizes.items())}

    def state_hash(self):
        states = []
        for w in self.workers:
            states.append({n: {'w': tensor_hash(p), 'x': tensor_hash(w.x[n]) if w.x else None,
                               'b': tensor_hash(w.b[n]) if w.b else None,
                               'adam': {k: tensor_hash(v) for k, v in w.opt.state.get(p, {}).items()}}
                           for n, p in w.params.items()})
        return sha256(canonical({'step': self.step, 'round': self.round, 'states': states})).hexdigest()

    def save(self, path, extra):
        self.validate_boundary()
        path = Path(path)
        temp = path.with_name(path.name + '.partial')
        if path.exists() or temp.exists(): raise ValueError('checkpoint destination already exists')
        temp.mkdir(parents=True)
        hashes = {}
        for i, w in enumerate(self.workers):
            file = temp / f'worker-{i}.pt'
            torch.save({'parameters': w.params, 'x': w.x, 'b': w.b, 'optimizer': w.opt.state_dict(),
                        'step': self.step, 'data_cursor': self.step, 'scheduler_position': self.step,
                        'clipped': w.clipped}, file)
            with file.open('rb') as f: os.fsync(f.fileno())
            hashes[file.name] = sha256(file.read_bytes()).hexdigest()
        rng_file = temp / 'rng.pt'
        torch.save({'torch': torch.get_rng_state(), 'python': random.getstate()}, rng_file)
        with rng_file.open('rb') as f: os.fsync(f.fileno())
        hashes[rng_file.name] = sha256(rng_file.read_bytes()).hexdigest()
        record = {'format': 1, 'manifest': self.manifest(), 'step': self.step, 'round': self.round,
                  'release': self.release, 'state_hash': self.state_hash(), 'files': hashes,
                  'snapshot_count': self.snapshot_count, 'extra': extra}
        with (temp / 'complete.json').open('wb') as f:
            f.write(canonical(record)); f.flush(); os.fsync(f.fileno())
        fd = os.open(temp, os.O_RDONLY)
        try: os.fsync(fd)
        finally: os.close(fd)
        os.rename(temp, path)
        fd = os.open(path.parent, os.O_RDONLY)
        try: os.fsync(fd)
        finally: os.close(fd)
        return record

    @classmethod
    def load(cls, path):
        path = Path(path)
        try:
            record = json.loads((path / 'complete.json').read_bytes())
            expected = {f'worker-{i}.pt' for i in range(4)} | {'rng.pt'}
            if record['format'] != 1 or set(record['files']) != expected or record['manifest']['runtime_source'] != provenance():
                raise ValueError('incompatible checkpoint provenance or file list')
            for name, digest in record['files'].items():
                if sha256((path / name).read_bytes()).hexdigest() != digest: raise ValueError('checkpoint file hash mismatch')
            obj = cls(**record['manifest']['config'])
            if obj.manifest() != record['manifest']: raise ValueError('checkpoint manifest mismatch')
            obj.step, obj.round, obj.release = record['step'], record['round'], record['release']
            obj.snapshot_count = record['snapshot_count']
            for i, w in enumerate(obj.workers):
                data = torch.load(path / f'worker-{i}.pt', map_location='cpu', weights_only=True)
                if set(data['parameters']) != set(w.params) or set(data['x']) != set(w.x) or set(data['b']) != set(w.b):
                    raise ValueError('checkpoint ownership mismatch')
                if any(data[k] != obj.step for k in ('step', 'data_cursor', 'scheduler_position')):
                    raise ValueError('checkpoint cursor mismatch')
                for key, target in [('parameters', w.params), ('x', w.x), ('b', w.b)]:
                    for n, tensor in target.items():
                        if data[key][n].shape != tensor.shape or data[key][n].dtype != torch.float32:
                            raise ValueError('checkpoint tensor shape/dtype mismatch')
                obj.validate_optimizer(w, data['optimizer'])
                with torch.no_grad():
                    for n, p in w.params.items(): p.copy_(data['parameters'][n])
                    for n in w.x: w.x[n].copy_(data['x'][n]); w.b[n].copy_(data['b'][n])
                w.opt.load_state_dict(data['optimizer'])
                w.clipped = data['clipped']
            obj.validate_boundary()
            if obj.state_hash() != record['state_hash']: raise ValueError('checkpoint state hash mismatch')
            rng = torch.load(path / 'rng.pt', map_location='cpu', weights_only=True)
            torch.set_rng_state(rng['torch']); random.setstate(rng['python'])
            return obj, record['extra']
        except (OSError, KeyError, TypeError, RuntimeError) as exc:
            raise ValueError('invalid checkpoint: ' + str(exc)) from exc

"""Four owned-only workers, direct peer reductions, separate full evaluator.

The parent coordinates metadata only. Sequential compute is the reference
screen; concurrent compute is the predeclared resource probe. Both execute the
same native arithmetic and actual AF_UNIX messaging.
"""
from hashlib import sha256
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import resource
import socket
import time
import traceback
import torch
from torch.nn import functional as F
from .data import Stream, test_batches
from .engine import Worker, Training, canonical, provenance, schedule, tensor_hash
from .messages import Endpoint, CHUNK, SCHEMA
from .models import make_model, parameter_map, Model
from .resources import allocation_profile

WORKERS = [f'worker-{i}' for i in range(4)]


def configuration(kind, arm, seed, lr, coverage=None, compute_schedule=None):
    if arm not in ('R', 'O', 'D8', 'D32', 'C1', 'C8', 'C32', 'A32'): raise ValueError('unknown arm')
    local = arm.startswith(('D', 'C', 'A'))
    coverage = (.5 if arm.startswith(('O', 'C', 'A')) else 1.) if coverage is None else coverage
    with torch.device('meta'):
        shapes = [{n: list(p.shape) for n, p in parameter_map(Model(kind, i, coverage)).items()} for i in range(4)]
    names = sorted(set().union(*(s.keys() for s in shapes)))
    holders = {n: [i for i in range(4) if n in shapes[i]] for n in names}
    shape = {n: shapes[holders[n][0]][n] for n in names}
    counts = {n: math.prod(s) for n, s in shape.items()}
    result = {'kind': kind, 'arm': arm, 'seed': seed, 'lr': lr, 'coverage': coverage,
            'local_updates': local, 'H': int(arm[1:]) if local else 1,
            'eta': 1. if arm == 'A32' else .7, 'mu': 0. if arm == 'A32' else .9,
            'holders': holders, 'shapes': shape, 'P': sum(counts.values()),
            'P_shared': sum(counts[n] for n in names if len(holders[n]) == 4),
            'P_i': [sum(counts[n] for n in names if i in holders[n]) for i in range(4)],
            'training_payload_bytes_per_round': 8 * sum(counts[n] * (len(holders[n]) - 1) for n in names),
            'aliases': {'head.weight': 'embedding.weight'} if kind == 'lm' else {},
            'dtype': 'float32', 'backend': 'cpu', 'threads_per_process': 2,
            'optimizer': {'betas': [.9, .95], 'eps': 1e-8, 'matrix_decay': .1, 'other_decay': 0.,
                          'clip': 1., 'foreach': False, 'fused': False, 'warmup_steps': 128, 'cosine_end': 2048},
            'schema': SCHEMA, 'runtime_source': provenance()}
    if compute_schedule is not None:
        schedule(lr, 0, compute_schedule)
        result['compute_schedule'] = dict(compute_schedule)
        del result['optimizer']['warmup_steps'], result['optimizer']['cosine_end']
        result['optimizer']['schedule'] = {'warmup_fraction': 1/16, 'final_fraction': .1, **compute_schedule}
    return result


def state_hash(w):
    return {n: {'w': tensor_hash(p), 'x': tensor_hash(w.x[n]) if w.x else None,
                'b': tensor_hash(w.b[n]) if w.b else None,
                'adam': {k: tensor_hash(v) for k, v in w.opt.state.get(p, {}).items()}}
            for n, p in w.params.items()}


def hashes(w, candidate=None):
    return {n: {'x': tensor_hash(p if candidate is not None or not w.x else w.x[n]),
                'b': tensor_hash(candidate[n] if candidate is not None and w.x else w.b[n]) if w.b else None}
            for n, p in w.params.items()}


def inventory(w):
    return {key: sum(t.numel() * t.element_size() for t in values) for key, values in {
        'parameters': list(w.params.values()), 'reference': list(w.x.values()),
        'outer_momentum': list(w.b.values()),
        'adam': [v for p in w.params.values() for v in w.opt.state.get(p, {}).values()],
        'gradients': [p.grad for p in w.params.values() if p.grad is not None]}.items()}


def validate(w, step, cfg):
    # Reuse the reviewed native optimizer validator without constructing extra models.
    reference = object.__new__(Training)
    reference.step, reference.config = step, cfg
    reference.validate_optimizer(w, w.opt.state_dict())
    if set(w.params) != {n for n, hs in cfg['holders'].items() if w.worker_id in hs}: raise ValueError('unowned parameter state')
    if w.x and (set(w.x) != set(w.params) or set(w.b) != set(w.params)): raise ValueError('unowned reference state')
    if step: Training._finite(w)
    for n, p in w.params.items():
        if not torch.isfinite(p).all() or (w.x and (not torch.isfinite(w.x[n]).all() or not torch.isfinite(w.b[n]).all())):
            raise ValueError('nonfinite committed state')
        if w.x and (p.data_ptr() == w.x[n].data_ptr() or not torch.equal(p, w.x[n])):
            raise ValueError('reference alias or incomplete release')


def setup():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def validate_record(record, cfg):
    if (record.get('format') != 2 or type(record['step']) is not int or type(record['round']) is not int
            or record['step'] < 0 or record['step'] != record['round']*cfg['H']
            or type(record['snapshot_count']) is not int or record['snapshot_count'] < 0):
        raise ValueError('invalid checkpoint format or boundary')


@torch.no_grad()
def reduce(w, endpoint, cfg):
    next_b, squares = {}, {}
    for n, hs in cfg['holders'].items():
        if w.worker_id not in hs: continue
        p = w.params[n]
        mean = w.x[n] - p if cfg['local_updates'] else p.grad
        flat, shape = mean.view(-1), list(p.shape)
        reducer = WORKERS[hs[0]]
        for chunk, start in enumerate(range(0, flat.numel(), CHUNK // 4)):
            target = flat[start:start + CHUNK // 4]
            if w.worker_id == hs[0]:
                for i in hs[1:]:
                    incoming = endpoint.tensor_receive(WORKERS[i], 'DELTA' if cfg['local_updates'] else 'GRAD', n, chunk, len(hs), shape, target.numel())
                    target.add_(incoming)
                    del incoming
                target.div_(len(hs))
                for i in hs[1:]: endpoint.tensor_send(WORKERS[i], 'MEAN', target, n, chunk, len(hs), shape)
            else:
                endpoint.tensor_send(reducer, 'DELTA' if cfg['local_updates'] else 'GRAD', target, n, chunk, len(hs), shape)
                incoming = endpoint.tensor_receive(reducer, 'MEAN', n, chunk, len(hs), shape, target.numel())
                target.copy_(incoming)
                del incoming
        if cfg['local_updates']:
            next_b[n] = w.b[n] * cfg['mu'] + mean
            p.copy_(w.x[n] - cfg['eta'] * (mean + cfg['mu'] * next_b[n]))
            if not torch.isfinite(p).all() or not torch.isfinite(next_b[n]).all(): raise ValueError('nonfinite outer update')
        elif w.worker_id == hs[0]: squares[n] = mean.double().square().sum().item()
    if not cfg['local_updates']:
        if w.worker_id == 0:
            for peer in WORKERS[1:]:
                data, _ = endpoint.receive(peer, 'NORM')
                expected = {n for n, hs in cfg['holders'].items() if WORKERS[hs[0]] == peer}
                if set(data['squares']) != expected: raise ValueError('invalid norm contributors')
                squares.update(data['squares'])
            norm = math.sqrt(sum(squares[n] for n in cfg['holders']))
            if not math.isfinite(norm): raise ValueError('nonfinite unique gradient norm')
            info = {'norm': norm, 'factor': min(1., 1. / (norm + 1e-6))}
            for peer in WORKERS[1:]: endpoint.send(peer, 'FACTOR', info)
        else:
            endpoint.send(WORKERS[0], 'NORM', {'squares': squares})
            info, _ = endpoint.receive(WORKERS[0], 'FACTOR')
        if not math.isfinite(info['norm']) or info['factor'] != min(1., 1. / (info['norm'] + 1e-6)): raise ValueError('invalid norm factor')
        for p in w.params.values(): p.grad.mul_(info['factor'])
        w.clipped += int(info['norm'] > 1)
        w.opt.step(); w.opt.zero_grad(set_to_none=True)
        Training._finite(w)
    return next_b


def worker_main(i, peers, run_id, cfg, timeout, data_root, checkpoint=None, profile_dir=None):
    endpoint = None
    try:
        setup()
        endpoint = Endpoint(WORKERS[i], peers, run_id, sha256(canonical(cfg)).hexdigest(), timeout)
        profiles = {}
        with allocation_profile(profile_dir, f'worker-{i}-initialization', profiles):
            w = Worker(cfg['kind'], cfg['arm'], i, cfg['seed'], cfg['lr'], cfg['coverage']); w.worker_id = i
            stream = Stream(cfg['kind'], cfg['seed'], data_root)
        if stream.manifest['hash'] != cfg['data_hash']: raise ValueError('dataset changed before worker initialization')
        step, phase, candidates = 0, 'RELEASED', None
        if checkpoint:
            record = json.loads((Path(checkpoint) / 'complete.json').read_bytes())
            validate_record(record, cfg)
            state = torch.load(Path(checkpoint) / f'worker-{i}.pt', weights_only=True)
            step = record['step']; endpoint.round = record['round']
            for key, target in [('parameters', w.params), ('x', w.x), ('b', w.b)]:
                if set(state[key]) != set(target): raise ValueError('checkpoint ownership mismatch')
                with torch.no_grad():
                    for n, p in target.items():
                        if state[key][n].shape != p.shape or state[key][n].dtype != p.dtype: raise ValueError('checkpoint shape/dtype mismatch')
                        p.copy_(state[key][n])
            reference = object.__new__(Training); reference.step, reference.config = step, cfg
            reference.validate_optimizer(w, state['optimizer'])
            w.opt.load_state_dict(state['optimizer']); w.clipped = state['clipped']
            if state['step'] != step or state['data_cursor'] != step: raise ValueError('checkpoint cursor mismatch')
            torch.set_rng_state(state['rng'])
        validate(w, step, cfg)
        endpoint.send('coordinator', 'INIT', {'hashes': hashes(w), 'shapes': {n: list(p.shape) for n, p in w.params.items()}, 'pid': os.getpid()})
        while True:
            command, _ = endpoint.receive('coordinator', None)
            action = endpoint.last_phase
            if action == 'LOCAL':
                if phase != 'RELEASED' or command['count'] != cfg['H']: raise ValueError('invalid local transition')
                phase = 'LOCAL'; losses, norms = [], []; start = time.monotonic()
                with allocation_profile(profile_dir if step == 0 else None, f'worker-{i}-first-local-round', profiles):
                    for _ in range(command['count']):
                        x, y = stream.batch_for(step, i)
                        w.opt.zero_grad(set_to_none=True)
                        for group in w.opt.param_groups: group['lr'] = schedule(cfg['lr'], step, cfg.get('compute_schedule'))
                        logits = w.model(x)
                        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
                        if not torch.isfinite(loss): raise ValueError('nonfinite loss')
                        loss.backward(); losses.append(loss.item())
                        if cfg['local_updates']:
                            norm = torch.nn.utils.clip_grad_norm_(w.model.parameters(), 1, foreach=False, error_if_nonfinite=True)
                            norms.append(norm.item()); w.clipped += int(norm > 1)
                            w.opt.step(); w.opt.zero_grad(set_to_none=True); Training._finite(w)
                        step += 1
                del x, y, logits, loss
                endpoint.send('coordinator', 'LOCAL_DONE', {'losses': losses, 'norms': norms, 'seconds': time.monotonic()-start, 'step': step})
            elif action == 'REDUCE':
                if phase != 'LOCAL': raise ValueError('invalid reduce transition')
                with allocation_profile(profile_dir, f'worker-{i}-reduce-{endpoint.round}', profiles):
                    candidates = reduce(w, endpoint, cfg)
                phase = 'PREPARED'
                endpoint.send('coordinator', 'PREPARED', {'hashes': hashes(w, candidates)})
            elif action == 'COMMIT':
                if phase != 'PREPARED' or command['hashes'] != hashes(w, candidates): raise ValueError('candidate disagreement')
                phase = 'COMMIT'
                endpoint.send('coordinator', 'INSTALLED', {'hashes': hashes(w, candidates)})
            elif action == 'RELEASE':
                if phase != 'COMMIT' or command['workers'] != WORKERS or any(command['hashes'].get(n) != h for n, h in hashes(w, candidates).items()): raise ValueError('incomplete release')
                with torch.no_grad():
                    for n, p in w.params.items():
                        if w.x: w.x[n].copy_(p); w.b[n].copy_(candidates[n])
                candidates = None; phase = 'RELEASED'
                endpoint.send('coordinator', 'RELEASED', {'step': step})
                endpoint.round += 1; endpoint.accepted.clear()
            elif action == 'EVALUATE':
                if phase != 'RELEASED' or any(command['hashes'].get(n) != h for n, h in hashes(w).items()): raise ValueError('unreleased snapshot')
                endpoint.accepted.clear()
                for n, hs in cfg['holders'].items():
                    if hs[0] != i: continue
                    request, _ = endpoint.receive('evaluator', 'SNAPSHOT_REQUEST')
                    source = w.x[n] if w.x else w.params[n]
                    if request != {'component': n, 'hash': tensor_hash(source)}: raise ValueError('snapshot request mismatch')
                    flat = source.view(-1)
                    for chunk, start in enumerate(range(0, flat.numel(), CHUNK // 4)):
                        endpoint.tensor_send('evaluator', 'SNAPSHOT', flat[start:start+CHUNK//4], n, chunk, len(hs), list(source.shape))
                endpoint.receive('evaluator', 'EVALUATION_DONE')
                endpoint.send('coordinator', 'EVALUATION_DONE')
            elif action == 'SAVE':
                if phase != 'RELEASED': raise ValueError('partial checkpoint')
                validate(w, step, cfg)
                path = Path(command['path']) / f'worker-{i}.pt'
                torch.save({'parameters': w.params, 'x': w.x, 'b': w.b, 'optimizer': w.opt.state_dict(),
                            'step': step, 'data_cursor': step, 'clipped': w.clipped, 'rng': torch.get_rng_state()}, path)
                with path.open('rb') as handle: os.fsync(handle.fileno())
                endpoint.send('coordinator', 'SAVED', {'file': path.name, 'hash': sha256(path.read_bytes()).hexdigest(),
                                                     'bytes': path.stat().st_size, 'state_hash': state_hash(w)})
            elif action == 'INSPECT':
                if phase != 'RELEASED': raise ValueError('inspection requires release')
                validate(w, step, cfg)
                endpoint.send('coordinator', 'INSPECTED', {'state_hash': state_hash(w), 'inventory': inventory(w), 'clipped': w.clipped,
                                                          'rss': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, 'stats': endpoint.stats(), 'profile': profiles})
            elif action == 'STOP': break
            else: raise ValueError('unexpected worker command')
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        if endpoint: endpoint.close()


def evaluator_main(peers, run_id, cfg, timeout, data_root, start_round, profile_dir=None):
    endpoint = None
    try:
        setup()
        endpoint = Endpoint('evaluator', peers, run_id, sha256(canonical(cfg)).hexdigest(), timeout)
        endpoint.round = start_round
        stream = Stream(cfg['kind'], cfg['seed'], data_root)
        profiles = {}
        if stream.manifest['hash'] != cfg['data_hash']: raise ValueError('dataset changed before evaluation')
        while True:
            command, _ = endpoint.receive('coordinator', None)
            action = endpoint.last_phase
            if action == 'STOP': break
            if action == 'RELEASE':
                endpoint.round += 1; continue
            if action == 'INSPECT':
                endpoint.send('coordinator', 'INSPECTED', {'state_hash': {}, 'inventory': {}, 'clipped': 0,
                                                          'rss': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, 'stats': endpoint.stats(), 'profile': profiles})
                continue
            if action != 'EVALUATE': raise ValueError('unexpected evaluator command')
            start = time.monotonic(); endpoint.accepted.clear()
            full = make_model(cfg['kind'], 0, 1, cfg['seed']).eval()
            with torch.no_grad(), allocation_profile(profile_dir, f'evaluator-round-{endpoint.round}', profiles):
                for n, p in parameter_map(full).items():
                    hs = cfg['holders'][n]; peer = WORKERS[hs[0]]
                    endpoint.send(peer, 'SNAPSHOT_REQUEST', {'component': n, 'hash': command['hashes'][n]['x']})
                    flat = p.view(-1)
                    for chunk, offset in enumerate(range(0, flat.numel(), CHUNK // 4)):
                        target = flat[offset:offset+CHUNK//4]
                        incoming = endpoint.tensor_receive(peer, 'SNAPSHOT', n, chunk, len(hs), list(p.shape), target.numel())
                        target.copy_(incoming); del incoming
                    if tensor_hash(p) != command['hashes'][n]['x']: raise ValueError('snapshot hash mismatch')
                assembly = time.monotonic() - start
                loss_sum = targets = 0
                batches = test_batches(Path(data_root).parents[1]/'.phase5/data') if command['split'] == 'test' else stream.evaluation_batches(command['split'])
                for x, y in batches:
                    logits = full(x)
                    loss_sum += F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction='sum').item()
                    targets += y.numel()
                loss = loss_sum / targets
                if not math.isfinite(loss): raise ValueError('nonfinite evaluation')
            del full, x, y, logits, p, flat, target
            for peer in WORKERS: endpoint.send(peer, 'EVALUATION_DONE')
            endpoint.send('coordinator', 'EVAL_RESULT', {'metrics': {'loss': loss, 'target_count': targets,
                          'assembly_seconds': assembly, 'evaluation_seconds': time.monotonic()-start,
                          'bits_per_byte': loss/math.log(2), 'byte_perplexity': math.exp(loss)}})
    finally:
        if endpoint: endpoint.close()


class ProcessTraining:
    def __init__(self, kind='residual', arm='R', seed=0, lr=.001, coverage=None, *, run_id='fixture',
                 data_root=None, concurrent=False, timeout=120, checkpoint=None, on_spawn=None, profile_dir=None,
                 compute_schedule=None):
        self.cfg = configuration(kind, arm, seed, lr, coverage, compute_schedule)
        # Pin data identity without putting a corpus or model tensor in the coordinator.
        if kind == 'lm': self.cfg['data_hash'] = json.loads((Path(data_root) / 'manifest.json').read_bytes())['hash']
        else:
            manifest = {'kind': 'seeded residual', 'train_seed': 10001, 'validation_seed': 10002, 'train': 4096, 'validation': 1024}
            self.cfg['data_hash'] = sha256(canonical(manifest)).hexdigest()
        self.concurrent = concurrent; self.step = self.round = self.snapshot_count = 0
        self.phase = 'STARTING'; self.processes = []; self.release = {}; self.children = {}
        if checkpoint:
            record = json.loads((Path(checkpoint) / 'complete.json').read_bytes())
            validate_record(record, self.cfg)
            if record['config'] != self.cfg: raise ValueError('incompatible checkpoint source/runtime/config')
            if set(record['files']) != {f'worker-{i}.pt' for i in range(4)}: raise ValueError('incomplete checkpoint')
            for name, info in record['files'].items():
                if sha256((Path(checkpoint)/name).read_bytes()).hexdigest() != info['hash']: raise ValueError('checkpoint file hash')
            self.step, self.round, self.snapshot_count = record['step'], record['round'], record['snapshot_count']
        names = ['coordinator'] + WORKERS + ['evaluator']
        endpoints = {name: {} for name in names}
        for index, a in enumerate(names):
            for b in names[index+1:]:
                left, right = socket.socketpair()
                endpoints[a][b], endpoints[b][a] = left, right
        self.endpoint = Endpoint('coordinator', endpoints['coordinator'], run_id, sha256(canonical(self.cfg)).hexdigest(), timeout)
        self.endpoint.round = self.round
        context = mp.get_context('spawn')
        try:
            for i, name in enumerate(WORKERS):
                process = context.Process(target=worker_main, args=(i, endpoints[name], run_id, self.cfg, timeout, data_root, checkpoint, profile_dir))
                process.start(); self.processes.append(process)
                if on_spawn: on_spawn(process)
                for sock in endpoints[name].values(): sock.close()
            process = context.Process(target=evaluator_main, args=(endpoints['evaluator'], run_id, self.cfg, timeout, data_root, self.round, profile_dir))
            process.start(); self.processes.append(process)
            if on_spawn: on_spawn(process)
            self.children['evaluator'] = process.pid
            for sock in endpoints['evaluator'].values(): sock.close()
            initial = {}
            for i, peer in enumerate(WORKERS):
                info, _ = self.endpoint.receive(peer, 'INIT'); self.children[peer] = info['pid']
                expected = {n: s for n, s in self.cfg['shapes'].items() if i in self.cfg['holders'][n]}
                if info['shapes'] != expected: raise ValueError('worker construction mismatch')
                initial[peer] = info['hashes']
            self.release = self.agree(initial)
            if checkpoint and record['release'] != self.release: raise ValueError('checkpoint release mismatch')
            self.phase = 'RELEASED'
            if checkpoint and record['state_hash'] != self.state_hash(): raise ValueError('checkpoint full state hash mismatch')
        except BaseException:
            self.close(abort=True); raise

    def agree(self, values):
        out = {}
        for n, hs in self.cfg['holders'].items():
            candidates = [values[WORKERS[i]][n] for i in hs]
            if any(v != candidates[0] for v in candidates): raise ValueError('holder hash disagreement')
            out[n] = candidates[0]
        return out

    def advance(self):
        if self.phase != 'RELEASED': raise ValueError('advance before release')
        self.phase = 'LOCAL'; results = {}
        if self.concurrent:
            for peer in WORKERS: self.endpoint.send(peer, 'LOCAL', {'count': self.cfg['H']})
            for peer in WORKERS: results[peer] = self.endpoint.receive(peer, 'LOCAL_DONE')[0]
        else:
            for peer in WORKERS:
                self.endpoint.send(peer, 'LOCAL', {'count': self.cfg['H']})
                results[peer] = self.endpoint.receive(peer, 'LOCAL_DONE')[0]
        if any(r['step'] != self.step+self.cfg['H'] for r in results.values()): raise ValueError('worker step mismatch')
        before = time.monotonic()
        self.phase = 'REDUCE'
        for peer in WORKERS: self.endpoint.send(peer, 'REDUCE')
        candidates = {peer: self.endpoint.receive(peer, 'PREPARED')[0]['hashes'] for peer in WORKERS}
        release = self.agree(candidates); self.phase = 'PREPARED'
        for peer in WORKERS: self.endpoint.send(peer, 'COMMIT', {'hashes': candidates[peer]})
        for peer in WORKERS:
            if self.endpoint.receive(peer, 'INSTALLED')[0]['hashes'] != candidates[peer]: raise ValueError('installation disagreement')
        self.phase = 'COMMIT'
        for peer in WORKERS + ['evaluator']: self.endpoint.send(peer, 'RELEASE', {'hashes': release, 'workers': WORKERS})
        for peer in WORKERS:
            if self.endpoint.receive(peer, 'RELEASED')[0]['step'] != self.step+self.cfg['H']: raise ValueError('release step mismatch')
        self.step += self.cfg['H']; self.round += 1; self.endpoint.round = self.round
        self.release = release; self.phase = 'RELEASED'
        return {'workers': results, 'synchronization_seconds': time.monotonic()-before}

    def evaluate(self, split):
        if self.phase != 'RELEASED': raise ValueError('evaluation before release')
        for peer in WORKERS + ['evaluator']: self.endpoint.send(peer, 'EVALUATE', {'split': split, 'hashes': self.release})
        metrics, _ = self.endpoint.receive('evaluator', 'EVAL_RESULT')
        for peer in WORKERS: self.endpoint.receive(peer, 'EVALUATION_DONE')
        self.snapshot_count += 1
        return dict(metrics['metrics'], step=self.step, split=split)

    def inspect(self):
        for peer in WORKERS + ['evaluator']: self.endpoint.send(peer, 'INSPECT')
        self.last_inspection = {}
        for peer in WORKERS + ['evaluator']:
            info, _ = self.endpoint.receive(peer, 'INSPECTED')
            # The sender's counters in this frame precede sending the frame itself.
            # Add its exact received serialized length, never an estimated header.
            stats = info['stats']; size = self.endpoint.last_received_size
            stats['application_bytes'] += size
            stats['by_category']['training_control'] = stats['by_category'].get('training_control', 0) + size
            stats['messages_by_category']['training_control'] = stats['messages_by_category'].get('training_control', 0) + 1
            stats['by_recipient']['coordinator'] = stats['by_recipient'].get('coordinator', 0) + size
            stats['max_single_frame_bytes'] = max(stats['max_single_frame_bytes'], size)
            self.last_inspection[peer] = info
        return self.last_inspection

    def state_hash(self, inspections=None):
        inspections = self.inspect() if inspections is None else inspections
        return sha256(canonical({'step': self.step, 'round': self.round,
                                 'states': [inspections[p]['state_hash'] for p in WORKERS]})).hexdigest()

    def save(self, path, extra):
        if self.phase != 'RELEASED': raise ValueError('partial checkpoint')
        path = Path(path); temp = path.with_name(path.name + '.partial')
        temp.mkdir(parents=True)
        for peer in WORKERS: self.endpoint.send(peer, 'SAVE', {'path': str(temp)})
        files, states = {}, {}
        for peer in WORKERS:
            info, _ = self.endpoint.receive(peer, 'SAVED')
            states[peer] = {'state_hash': info.pop('state_hash')}; name = info.pop('file'); files[name] = info
        record = {'format': 2, 'config': self.cfg, 'step': self.step, 'round': self.round,
                  'release': self.release, 'snapshot_count': self.snapshot_count,
                  'files': files, 'state_hash': self.state_hash(states), 'extra': extra}
        with (temp / 'complete.json').open('wb') as handle:
            handle.write(canonical(record)); handle.flush(); os.fsync(handle.fileno())
        fd = os.open(temp, os.O_RDONLY)
        try: os.fsync(fd)
        finally: os.close(fd)
        os.rename(temp, path)
        fd = os.open(path.parent, os.O_RDONLY)
        try: os.fsync(fd)
        finally: os.close(fd)
        return record

    def close(self, abort=False):
        if not abort:
            for peer in WORKERS + ['evaluator']:
                try: self.endpoint.send(peer, 'STOP')
                except (OSError, EOFError): pass
        for process in self.processes:
            process.join(2 if not abort else .1)
            if process.is_alive(): process.terminate(); process.join(2)
            if process.is_alive(): process.kill(); process.join()
        self.endpoint.close()

    def __enter__(self): return self
    def __exit__(self, exc_type, exc_value, tb): self.close(abort=exc_type is not None)

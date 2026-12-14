"""Complete-boundary checkpoints; exact source/config and owned-state validation."""
import json
import os
from pathlib import Path
import torch
from .optim import validate_optimizer
from .state import state_hash, validate
from .utils import file_hash


def read_record(path, cfg):
    if cfg.get('checkpoint_layout') == 'weights':
        raise ValueError('weights-only screening snapshots cannot resume or access holdout')
    path = Path(path)
    record = json.loads((path / 'complete.json').read_text())
    if record.get('format') != 4 or record.get('config') != cfg:
        raise ValueError('incompatible checkpoint source/runtime/config')
    if (type(record['step']) is not int or record['step'] < 0 or type(record['round']) is not int
            or record['step'] != record['round'] * cfg['H']
            or type(record['snapshot_count']) is not int or record['snapshot_count'] < 0):
        raise ValueError('invalid checkpoint boundary')
    if set(record['files']) != {f'worker-{i}.pt' for i in range(cfg['num_workers'])}:
        raise ValueError('incomplete checkpoint')
    for name, info in record['files'].items():
        if file_hash(path / name) != info['hash']:
            raise ValueError('checkpoint file hash mismatch')
    return record


def verify_holders(cfg, states):
    for name, ranks in cfg['holders'].items():
        hashes = [states[f'worker-{rank}']['state_hash'][name] for rank in ranks]
        if (any(h['w'] != hashes[0]['w'] or h['b'] != hashes[0]['b'] for h in hashes)
                or (cfg['local_updates'] and any(h['w'] != h['x'] for h in hashes))):
            raise ValueError(f'released holder disagreement for {name}')


def save_worker(worker, step, directory):
    validate(worker, step)
    path = Path(directory) / f'worker-{worker.worker_id}.pt'
    layout = worker.cfg.get('checkpoint_layout', 'full')
    state = {'parameters': worker.params, 'x': worker.x, 'b': worker.b,
             'optimizer': worker.opt.state_dict(), 'step': step, 'data_cursor': step,
             'clipped': worker.clipped, 'rng': torch.get_rng_state(),
             'cuda_rng': torch.cuda.get_rng_state(worker.device) if worker.device != 'cpu' else None}
    if layout != 'full':
        # The coordinator verifies all copies by hash before committing the directory.
        for key in ('parameters', 'b'):
            state[key] = {n: p for n, p in state[key].items()
                          if worker.worker_id == worker.cfg['holders'][n][0]}
        del state['x']  # validate() requires equality to the released parameters.
        if layout == 'weights':
            state = {'parameters': state['parameters'], 'step': step}
        state['layout'] = layout
    torch.save(state, path)
    with path.open('rb') as handle:
        os.fsync(handle.fileno())
    return {'file': path.name, 'hash': file_hash(path), 'bytes': path.stat().st_size,
            'state_hash': state_hash(worker)}


def restore_worker(worker, step, directory):
    path = Path(directory) / f'worker-{worker.worker_id}.pt'
    if worker.cfg.get('checkpoint_layout') == 'shared':
        # Map other files lazily. Adam, RNG and counters always come from this rank.
        files = {}
        for owner in {worker.cfg['holders'][n][0] for n in worker.params} | {worker.worker_id}:
            files[owner] = torch.load(Path(directory) / f'worker-{owner}.pt',
                                      map_location='cpu', weights_only=True, mmap=True)
            if files[owner].get('layout') != 'shared':
                raise ValueError('shared checkpoint layout mismatch')
        saved = dict(files[worker.worker_id])
        for key, tensors in (('parameters', worker.params), ('b', worker.b)):
            saved[key] = {n: files[worker.cfg['holders'][n][0]][key][n] for n in tensors}
        saved['x'] = saved['parameters'] if worker.x else {}
    else:
        saved = torch.load(path, map_location='cpu', weights_only=True)
    if saved['step'] != step or saved['data_cursor'] != step or type(saved['clipped']) is not int or not 0 <= saved['clipped'] <= step:
        raise ValueError('checkpoint counter mismatch')
    with torch.no_grad():
        for key, target in (('parameters', worker.params), ('x', worker.x), ('b', worker.b)):
            if set(saved[key]) != set(target):
                raise ValueError('checkpoint ownership mismatch')
            for name, parameter in target.items():
                value = saved[key][name]
                if value.shape != parameter.shape or value.dtype != parameter.dtype or not torch.isfinite(value).all():
                    raise ValueError('checkpoint tensor mismatch')
                parameter.copy_(value)
    validate_optimizer(worker, saved['optimizer'], step)
    worker.opt.load_state_dict(saved['optimizer'])
    worker.clipped = saved['clipped']
    torch.set_rng_state(saved['rng'])
    if worker.device != 'cpu':
        torch.cuda.set_rng_state(saved['cuda_rng'], worker.device)
    validate(worker, step)

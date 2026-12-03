"""Complete-boundary checkpoints; exact source/config and owned-state validation."""
import json
import os
from pathlib import Path
import torch
from .optim import validate_optimizer
from .state import state_hash, validate
from .utils import file_hash


def read_record(path, cfg):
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


def save_worker(worker, step, directory):
    validate(worker, step)
    path = Path(directory) / f'worker-{worker.worker_id}.pt'
    torch.save({'parameters': worker.params, 'x': worker.x, 'b': worker.b,
                'optimizer': worker.opt.state_dict(), 'step': step, 'data_cursor': step,
                'clipped': worker.clipped, 'rng': torch.get_rng_state(),
                'cuda_rng': torch.cuda.get_rng_state(worker.device) if worker.device != 'cpu' else None}, path)
    with path.open('rb') as handle:
        os.fsync(handle.fileno())
    return {'file': path.name, 'hash': file_hash(path), 'bytes': path.stat().st_size,
            'state_hash': state_hash(worker)}


def restore_worker(worker, step, directory):
    path = Path(directory) / f'worker-{worker.worker_id}.pt'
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

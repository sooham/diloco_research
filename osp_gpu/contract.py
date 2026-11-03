"""Frozen, deliberately small staged pilot; no quality-success threshold."""
from hashlib import sha256
import json
import math
from pathlib import Path
from .runtime import configuration

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT/'research/phase6'
ARMS = ('D8', 'D32', 'C32')
TOTAL_SECONDS = 6000


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    with temp.open('w') as out:
        json.dump(obj, out, sort_keys=True, indent=2, allow_nan=False)
        out.write('\n'); out.flush()
        import os
        os.fsync(out.fileno())
    temp.replace(path)


def flops(cfg):
    """Same structural estimate as Phase 5; width is explicit, not hardware FLOPs."""
    d = 128 if cfg['model_size'] == 'tiny' else 512
    total = 0
    for i in range(4):
        blocks = len({n.split('.')[1] for n, hs in cfg['holders'].items() if n.startswith('blocks.') and i in hs})
        forward = blocks*(24*2*128*d*d + 4*2*128*128*d) + 2*2*128*d*256
        total += 3*forward + 16*cfg['P_i'][i]
    total += sum(math.prod(cfg['shapes'][n])*(8*len(hs)+1)/cfg['H'] for n, hs in cfg['holders'].items())
    return int(total)


def matrix():
    budget = 512*flops(configuration('lm', 'D8', 7, .001, model_size='small'))
    rows = [{'id': 'A-correctness', 'stage': 'A', 'arm': 'C8', 'kind': 'lm',
             'model_size': 'tiny', 'steps': 16, 'seconds': 600, 'max_sessions': 1,
             'gpu_count': 1, 'purpose': 'CPU agreement and uninterrupted/resumed GPU equality; 32 total GPU updates'}]
    for stage in ('B', 'C'):
        for arm in ARMS:
            size = 'tiny' if stage == 'B' else 'small'
            cfg = configuration('lm', arm, 7, .001, model_size=size)
            per_step = flops(cfg)
            # D8 sets the common budget. Floor every arm
            # to a complete synchronization round inside the same budget.
            steps = 64 if stage == 'B' else cfg['H']*(budget//(cfg['H']*per_step))
            rows.append({'id': stage+'-'+arm, 'stage': stage, 'arm': arm, 'kind': 'lm',
                         'model_size': size, 'steps': steps, 'seconds': 600 if stage == 'B' else 1200,
                         'max_sessions': 2,
                         'gpu_count': 4, 'seed': 7, 'lr': .001,
                         'compute_schedule': {'budget': budget, 'per_step': per_step} if stage == 'C' else None,
                         'evaluation_steps': ([0, 32, 64] if stage == 'B' else
                                              [cfg['H']*(k*budget//(8*cfg['H']*per_step)) for k in range(9)]),
                         'planned_pause_step': 32 if stage == 'B' and arm == 'C32' else None,
                         'purpose': 'transport/restart correctness' if stage == 'B' else 'single-seed fixed-compute pilot curves'})
    return {'version': 1, 'total_seconds': TOTAL_SECONDS, 'attempts': 7, 'retries': 0,
            'quality_target': None, 'quality_pass_claim': False, 'rows': rows,
            'evaluation': {'split': 'monitor', 'segments': 128, 'target_bytes': 16384,
                           'historical_Q_comparable': False, 'test_access': False}}


def verify_data(root):
    root = Path(root)
    expected = json.loads((DIRECTORY/'dataset_manifest.json').read_bytes())
    actual = json.loads((root/'manifest.json').read_bytes())
    if actual != expected: raise ValueError('dataset manifest mismatch')
    for split, info in expected['splits'].items():
        if sha256((root/(split+'.bin')).read_bytes()).hexdigest() != info['sha256']:
            raise ValueError('dataset bytes mismatch: '+split)
    return expected['hash']


def freeze_files():
    files = [p for d in ('osp_gpu', 'osp_training', 'osp_diloco', 'tests_gpu') for p in (ROOT/d).glob('*.py')]
    files += [p for p in DIRECTORY.iterdir() if p.is_file() and p.name not in
              ('freeze.json', 'technical_approval.json', 'REVIEW.md', 'LOCAL_VALIDATION.json')]
    files += [p for p in (DIRECTORY/'local_evidence').rglob('*') if p.is_file()]
    return {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in sorted(files)}


def verify_freeze():
    frozen = json.loads((DIRECTORY/'freeze.json').read_bytes())
    if frozen['files'] != freeze_files(): raise ValueError('source/config/environment freeze mismatch')
    if frozen['matrix'] != matrix(): raise ValueError('pilot matrix changed')
    if frozen['local_validation_sha256'] != sha256((DIRECTORY/'LOCAL_VALIDATION.json').read_bytes()).hexdigest():
        raise ValueError('local validation artifact changed')
    approval = json.loads((DIRECTORY/'technical_approval.json').read_bytes())
    if approval.get('status') != 'approved' or approval.get('freeze_sha256') != sha256((DIRECTORY/'freeze.json').read_bytes()).hexdigest():
        raise ValueError('technical package approval missing or stale')
    return frozen

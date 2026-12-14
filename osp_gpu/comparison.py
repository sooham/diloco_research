"""Generate matched C4 configurations for DDP, DiLoCo, SDP, and DiLoCo + SDP.

This only writes configuration files. Data preparation and training are separate.

Example: python -m osp_gpu.comparison --stage screening --steps 400 --seconds 3600
    --data-root /workspace/osp-data/c4-screening --output /workspace/osp-plans/screening
"""
import argparse
import copy
from hashlib import sha256
import json
import math
from pathlib import Path

from .balanced import balanced_block_holders
from .run import resolve


def write_config(path, value):
    """Keep generated files readable; the bundle records their exact file hashes."""
    payload = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
    path.write_bytes(payload)
    return sha256(payload).hexdigest()


def subnetwork_assignment(layers, workers=2, coverage=None):
    """Freeze the assignment independently of the method, interval and training seed."""
    if type(workers) is not int or workers < 1:
        raise ValueError('workers must be a positive integer')
    if coverage is None and (layers, workers) == (3, 2):
        # Keep the shipped 60M recipe. Three single-owner blocks cannot
        # be divided equally between two workers. Explicit requests stay strict.
        holders = [[0, 1], [0], [1]]
    else:
        if coverage is None:
            coverage = 0.5
        if type(coverage) not in (float, int) or not 0 < coverage <= 1:
            raise ValueError('coverage must be in (0, 1]')
        replicas = round(workers * coverage)
        if not math.isclose(workers * coverage, replicas, rel_tol=0, abs_tol=1e-12):
            raise ValueError('coverage * workers must be an integer replica count')
        holders = balanced_block_holders(layers, workers, replicas)
    return {'strategy': 'explicit', 'block_holders': holders}


def specifications(stage, steps, seconds, data_root, *, seed=7, model_scale='60M',
                   workers=2, coverage=None, sync_interval=50):
    if stage not in ('screening', 'full') or model_scale not in ('60M', '150M', '400M'):
        raise ValueError('unknown comparison stage or model scale')
    if type(sync_interval) is not int or sync_interval < 1:
        raise ValueError('sync_interval must be a positive integer')
    root = Path(__file__).resolve().parent
    base = json.loads((root / 'configs/preliminary_r_c4.json').read_text())
    catalog = json.loads((root / 'diloco.json').read_text())
    base['model'] = {**catalog['common']['model'], **catalog['variants']['diloco_' + model_scale]['model']}
    assignment = subnetwork_assignment(base['model']['n_layer'], workers, coverage)
    base['experiment']['workers'] = workers
    base['execution']['devices'] = [f'cuda:{rank}' for rank in range(workers)]
    dataset = base['dataset']
    dataset['cache_layout'] = 'sharded'
    indices = (0, 256, 512, 768) if stage == 'screening' else range(1024)
    dataset['splits']['train'] = {'files': [f'en/c4-train.{i:05d}-of-01024.json.gz' for i in indices],
                                  'max_bytes': 2 * 2**30 if stage == 'screening' else None}
    for index, split in enumerate(('monitor', 'tune', 'holdout')):
        dataset['splits'][split] = {'files': [f'en/c4-validation.{index:05d}-of-00008.json.gz'], 'max_bytes': 8 * 2**20}
    base['data_root'] = str(Path(data_root).expanduser().resolve())
    base['training'].update(seed=seed, shuffle_block_segments=65536,
                            microbatch_size=catalog['common']['training']['microbatch_size'])
    base['execution'].update(evaluation_segments=1024, timeout=840)
    # Keep observations on the same released steps for all four methods.
    def boundary(interval):
        return ((interval + sync_interval - 1) // sync_interval) * sync_interval

    base['run'].update(steps=steps, seconds=seconds, evaluation_interval=boundary(50 if stage == 'screening' else 1000),
                       checkpoint_interval=steps if stage == 'screening' else boundary(10000),
                       max_sessions=1 if stage == 'screening' else 4, allow_data_reuse=False)
    results, plans = {}, {}
    diloco, combined = f'D{sync_interval}', f'C{sync_interval}'
    for arm in ('R', diloco, 'O', combined):
        spec = copy.deepcopy(base)
        spec['experiment']['arm'] = arm
        if arm in ('O', combined):
            spec['experiment']['assignment'] = assignment
        if arm in (diloco, combined):
            spec['training']['outer_optimizer'] = copy.deepcopy(catalog['common']['training']['outer_optimizer'])
        spec['execution']['gradient_backend'] = 'ddp' if arm == 'R' else 'manual'
        # resolve copies the input and builds metadata only.
        results[arm], plans[arm], _ = resolve(spec)

    if plans['O']['holders'] != plans[combined]['holders']:
        raise ValueError('SDP and combined tensor ownership differs')
    for arm in ('O', combined):
        plan = plans[arm]
        if plan['block_holders'] != assignment['block_holders'] or len(set(plan['P_i'])) != 1:
            raise ValueError('resolved subnetwork assignment is inconsistent or unbalanced')
        # Single-owner tensors skip training collectives. SDP also reduces
        # one clipping scalar per rank, which is identical across ranks.
        operands = [sum(math.prod(plan['shapes'][name]) for name, group in plan['holders'].items()
                        if len(group) > 1 and rank in group) for rank in range(workers)]
        if len(set(operands)) != 1:
            raise ValueError('unequal training collective operand counts')
    return results


def generate(output, **options):
    specs = specifications(**options)
    root = Path(output)
    if root.exists() and any(root.iterdir()):
        raise ValueError('comparison output must be empty; preserve existing freezes')
    root.mkdir(parents=True, exist_ok=True)
    files = {}
    for arm, spec in specs.items():
        name = arm.lower() + '.json'
        files[name] = write_config(root / name, spec)
    reference = specs['R']
    global_batch = reference['experiment']['workers'] * reference['training']['batch_size']
    write_config(root / 'comparison.json', {'purpose': 'proposed equal-data comparison; not run authorization',
        'stage': options['stage'], 'files': files, 'model': reference['model'],
        'global_target_tokens_per_arm': reference['run']['steps'] * global_batch * reference['model']['block_size'],
        'holdout_policy': 'Prepared separately; training automatically evaluates monitor only. Final once-only evaluation requires a separate gate.',
        'hardware_scope': f"{reference['experiment']['workers']} workers on one host",
        'block_holders': specs['O']['experiment']['assignment']['block_holders']})
    return root


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('screening', 'full'), required=True)
    parser.add_argument('--steps', type=int, required=True, help='Local updates per worker, divisible by the sync interval')
    parser.add_argument('--seconds', type=float, required=True, help='Supervised time limit per arm, excluding data preparation')
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--model-scale', choices=('60M', '150M', '400M'), default='60M')
    parser.add_argument('--workers', type=int, default=2, help='Number of GPUs on one host (default 2)')
    parser.add_argument('--coverage', type=float, help='Fraction of GPUs holding each block in SDP and combined')
    parser.add_argument('--sync-interval', type=int, default=50, help='Local updates per DiLoCo and combined round')
    args = vars(parser.parse_args())
    try:
        print(generate(**args))
    except ValueError as exc:
        parser.error(str(exc))

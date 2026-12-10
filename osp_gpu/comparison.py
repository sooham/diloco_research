"""Generate a reviewable R/D50/C50 comparison; never download data or launch jobs.

Example: python -m osp_gpu.comparison --stage screening --steps 400 --seconds 3600
    --data-root /workspace/osp-data/c4-screening --output /workspace/osp-plans/screening
"""
import argparse
import copy
from hashlib import sha256
import json
from pathlib import Path

from .run import resolve


def write_config(path, value):
    """Keep generated files readable; the bundle records their exact file hashes."""
    payload = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
    path.write_bytes(payload)
    return sha256(payload).hexdigest()


def specifications(stage, steps, seconds, data_root, *, seed=7, model_scale='60M'):
    if stage not in ('screening', 'full') or model_scale not in ('60M', '150M', '400M'):
        raise ValueError('unknown comparison stage or model scale')
    root = Path(__file__).resolve().parent
    base = json.loads((root / 'configs/preliminary_r_c4.json').read_text())
    catalog = json.loads((root / 'diloco.json').read_text())
    base['model'].update(catalog['variants']['diloco_' + model_scale]['model'])
    dataset = base['dataset']
    dataset['cache_layout'] = 'sharded'
    indices = (0, 256, 512, 768) if stage == 'screening' else range(1024)
    dataset['splits']['train'] = {'files': [f'en/c4-train.{i:05d}-of-01024.json.gz' for i in indices],
                                  'max_bytes': 2 * 2**30 if stage == 'screening' else None}
    for index, split in enumerate(('monitor', 'tune', 'holdout')):
        dataset['splits'][split] = {'files': [f'en/c4-validation.{index:05d}-of-00008.json.gz'], 'max_bytes': 8 * 2**20}
    base['data_root'] = str(Path(data_root).expanduser().resolve())
    base['training'].update(seed=seed, shuffle_block_segments=65536)
    base['execution'].update(evaluation_segments=1024, timeout=840)
    base['run'].update(steps=steps, seconds=seconds, evaluation_interval=50 if stage == 'screening' else 1000,
                       checkpoint_interval=steps if stage == 'screening' else 10000,
                       max_sessions=1 if stage == 'screening' else 4, allow_data_reuse=False)
    results = {}
    for arm in ('R', 'D50', 'C50'):
        spec = copy.deepcopy(base)
        spec['experiment']['arm'] = arm
        if arm != 'R':
            spec['execution']['gradient_backend'] = 'manual'
            spec['training']['outer_optimizer'] = {'type': 'nesterov', 'lr': .7, 'momentum': .9}
        if arm == 'C50':
            layers = spec['model']['n_layer']
            holders = [[0, 1], [0], [1]] if layers == 3 else [
                [0, 1] if index in (0, layers - 1) else [(index - 1) % 2] for index in range(layers)]
            spec['experiment']['assignment'] = {'strategy': 'explicit', 'block_holders': holders}
        # Validation resolves all defaults but constructs no models or CUDA contexts.
        results[arm] = resolve(spec)[0]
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
    write_config(root / 'comparison.json', {'purpose': 'proposed equal-data comparison; not run authorization',
        'stage': options['stage'], 'files': files, 'model': specs['R']['model'],
        'global_target_tokens_per_arm': specs['R']['run']['steps'] * 2 * 512 * specs['R']['model']['block_size'],
        'holdout_policy': 'Prepared separately; training automatically evaluates monitor only. Final once-only evaluation requires a separate gate.',
        'hardware_scope': 'Two-worker adaptation. Larger model sizes require a separate memory/throughput check.'})
    return root


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('screening', 'full'), required=True)
    parser.add_argument('--steps', type=int, required=True)
    parser.add_argument('--seconds', type=float, required=True)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--model-scale', choices=('60M', '150M', '400M'), default='60M')
    args = vars(parser.parse_args())
    print(generate(**args))

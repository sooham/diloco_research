"""Prepare bounded two-GPU D50/O/C50 timing plans. Never start training."""
import argparse
import json
from pathlib import Path

from ..comparison import specifications
from ..corpus import prepare
from ..run import resolve


def plans(workspace):
    cache = workspace / 'osp-data/c4-methods-profile'
    for scale in ('60M', '150M'):
        specs = specifications('screening', 50, 300, cache, model_scale=scale)
        directory = workspace / 'osp-plans' / f'profile-methods-{scale.lower()}-seed7'
        for arm in ('D50', 'O', 'C50'):
            spec = specs[arm]
            splits = spec['dataset']['splits']
            splits['train']['max_bytes'] = 256 * 2**20
            spec['dataset']['splits'] = {k: splits[k] for k in ('train', 'monitor')}
            steps = 8 if arm == 'O' else 50
            spec['run'].update(steps=steps, evaluation_interval=steps, checkpoint_interval=steps)
            resolve(spec)
            yield directory / (arm.lower() + '.json'), spec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, default=Path('/workspace'))
    profiles = list(plans(parser.parse_args().workspace.expanduser().resolve()))
    for path, spec in profiles:
        if path.exists() and json.loads(path.read_text()) != spec:
            raise FileExistsError(f'Different profile already exists at {path}')
    cache = profiles[0][1]
    manifest, _ = prepare(cache['data_root'], cache['dataset'], resume=True)
    print('C4 profile cache', manifest['hash'])
    for path, spec in profiles:
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('x') as out:
                out.write(json.dumps(spec, indent=2, sort_keys=True) + '\n')
        print(path)


if __name__ == '__main__':
    main()

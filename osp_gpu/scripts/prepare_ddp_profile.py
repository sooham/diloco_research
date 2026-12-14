"""Prepare the small C4 cache and two eight-update DDP plans. Never launch training."""
import argparse
import json
from pathlib import Path

from ..corpus import prepare
from ..run import resolve


def plans(workspace):
    package = Path(__file__).resolve().parents[1]
    catalog = json.loads((package / 'diloco.json').read_text())
    for scale in ('60M', '150M'):
        spec = json.loads((package / 'configs/screening_c4/r.json').read_text())
        spec['model'] = {**catalog['common']['model'], **catalog['variants']['diloco_' + scale]['model']}
        spec['data_root'] = str(workspace / 'osp-data/c4-ddp-profile')
        splits = spec['dataset']['splits']
        splits['train']['max_bytes'] = 128 * 2**20
        spec['dataset']['splits'] = {name: splits[name] for name in ('train', 'monitor')}
        spec['run'].update(steps=8, checkpoint_interval=8, evaluation_interval=8,
                           seconds=300, max_sessions=1, allow_data_reuse=False)
        resolve(spec)
        yield workspace / 'osp-plans' / f'profile-{scale.lower()}-seed7' / 'r.json', spec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, default=Path('/workspace'))
    args = parser.parse_args()
    profiles = list(plans(args.workspace.expanduser().resolve()))
    for path, spec in profiles:
        if path.exists() and json.loads(path.read_text()) != spec:
            raise FileExistsError(f'Different profile already exists at {path}')
    cache = profiles[0][1]
    manifest, _ = prepare(cache['data_root'], cache['dataset'], resume=True)
    print('C4 profile cache', manifest['hash'])
    for path, spec in profiles:
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('x') as output:
                output.write(json.dumps(spec, indent=2, sort_keys=True) + '\n')
        print(path)


if __name__ == '__main__':
    main()

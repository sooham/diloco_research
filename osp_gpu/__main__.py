"""Usage: python -m osp_gpu {validate,prepare-data,run,reconcile}."""
import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('validate', 'prepare-data', 'run', 'reconcile', '_child'))
    parser.add_argument('--config', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--data-root', type=Path)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    if args.command in ('validate', 'run'):
        if not args.config:
            parser.error('--config is required')
        from .run import resolve, launch
        spec = json.loads(args.config.read_text())
        if args.command == 'validate':
            spec, plan, _ = resolve(spec)
            print(json.dumps({'spec': spec, 'plan': plan}, indent=2))
        else:
            if not args.output:
                parser.error('--output is required')
            result = launch(spec, args.output, args.resume)
            print(json.dumps(result, indent=2))
            if result['status'] == 'failed':
                raise SystemExit(1)
    elif args.command == 'prepare-data':
        from .data import prepare
        dataset = None
        if args.config:
            from .run import resolve
            spec, plan, _ = resolve(json.loads(args.config.read_text()))
            if plan['kind'] != 'lm':
                parser.error('synthetic residual data needs no preparation')
            dataset = plan['dataset']
            root = args.data_root or Path(spec['data_root'])
        else:
            root = args.data_root
        if not root:
            parser.error('prepare-data requires --config or --data-root')
        manifest, seconds = prepare(root, dataset)
        print(json.dumps({'manifest': manifest, 'seconds': seconds}, indent=2))
    elif args.command == '_child':
        if not args.output:
            parser.error('--output is required')
        from .run import run_child
        run_child(args.output, args.resume)
    else:
        if not args.output:
            parser.error('--output is required')
        from .guard import locked, reconcile
        with locked(args.output):
            reconcile(args.output)


if __name__ == '__main__':
    main()

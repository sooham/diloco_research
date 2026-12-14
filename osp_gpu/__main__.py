"""Usage: python -m osp_gpu {validate,prepare-data,run,reconcile}."""
import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('validate', 'prepare-data', 'run', 'reconcile', '_child'))
    parser.add_argument('--config', type=Path)
    destination = parser.add_mutually_exclusive_group()
    destination.add_argument('--output', type=Path, help='exact run directory, required for resume')
    destination.add_argument('--experiment-dir', type=Path, metavar='DIR',
                             help='create a fresh directory under DIR named by method and UTC timestamp')
    parser.add_argument('--data-root', type=Path)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--tensorboard', action='store_true',
                        help='mirror run metrics to TensorBoard (off by default)')
    parser.add_argument('--tensorboard-dir', type=Path, metavar='ROOT',
                        help='event root for --tensorboard, above experiment and method')
    parser.add_argument('--resume-data', action='store_true', help='reuse verified completed shards of an interrupted preparation')
    parser.add_argument('--tokenizer-threads', type=int, metavar='N',
                        help='CPU threads for sharded SentencePiece preparation (default up to 12, 1 for serial)')
    parser.add_argument('--min-free-bytes', type=int, default=10 * 2**30, help='free disk reserve during sharded preparation')
    args = parser.parse_args()
    if args.tokenizer_threads is not None and (args.command != 'prepare-data' or args.tokenizer_threads < 1):
        parser.error('--tokenizer-threads requires prepare-data and a positive integer')
    if args.experiment_dir is not None and (args.command != 'run' or args.resume):
        parser.error('--experiment-dir is for fresh runs only. Resume with --output and the exact run directory')
    if args.tensorboard_dir is not None and not args.tensorboard:
        parser.error('--tensorboard-dir requires --tensorboard')
    if args.tensorboard and args.command != 'run':
        parser.error('--tensorboard is only available for run')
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
            if not args.output and not args.experiment_dir:
                parser.error('run requires --output or --experiment-dir')
            result = launch(spec, args.output, args.resume, tensorboard=args.tensorboard,
                            tensorboard_dir=args.tensorboard_dir, experiment_dir=args.experiment_dir)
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
        manifest, seconds = prepare(root, dataset, resume=args.resume_data, min_free_bytes=args.min_free_bytes,
                                    tokenizer_threads=args.tokenizer_threads)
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

"""Prepare or resume the full English C4 cache without writing a study plan."""
import argparse
import os
from pathlib import Path

from ..corpus import prepare


def main(argv=None):
    # The spawned packing workers only need the corpus code, not torch.
    from ..comparison import specifications

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', required=True, type=Path)
    parser.add_argument('--tokenizer-threads', type=int, default=4, help='SentencePiece threads per worker')
    parser.add_argument('--shard-workers', default='auto', help='parallel training shards (auto, or a positive integer)')
    args = parser.parse_args(argv)
    if args.tokenizer_threads < 1:
        parser.error('--tokenizer-threads must be positive')
    if args.shard_workers == 'auto':
        cpus = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count()
        workers = min(16, max(1, (cpus or 1) // max(4, args.tokenizer_threads)))
    elif args.shard_workers.isdecimal() and int(args.shard_workers) > 0:
        workers = int(args.shard_workers)
    else:
        parser.error('--shard-workers must be auto or a positive integer')

    # All arms and model sizes share the same dataset. The comparison builder
    # needs run limits for its metadata, but preparation never launches a run.
    dataset = specifications('full', steps=2400, seconds=1080, data_root=args.data_root,
                             model_scale='150M', workers=4)['R']['dataset']
    count = len(dataset['splits']['train']['files'])
    print(f'Preparing {count} English C4 training shards in {args.data_root} with {workers} workers', flush=True)
    manifest, seconds = prepare(args.data_root, dataset, resume=True,
                                tokenizer_threads=args.tokenizer_threads, shard_workers=workers)
    print(f"{manifest['splits']['train']['tokens']:,} training tokens ready in {seconds:.1f}s")
    print(args.data_root / 'manifest.json')


if __name__ == '__main__':
    main()

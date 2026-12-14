"""Prepare or resume the full English C4 cache without writing a study plan."""
import argparse
from pathlib import Path

from ..comparison import specifications
from ..corpus import prepare


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', required=True, type=Path)
    parser.add_argument('--tokenizer-threads', type=int, default=12)
    args = parser.parse_args(argv)

    # All arms and model sizes share the same dataset. The comparison builder
    # needs run limits for its metadata, but preparation never launches a run.
    dataset = specifications('full', steps=2400, seconds=1080, data_root=args.data_root,
                             model_scale='150M', workers=4)['R']['dataset']
    count = len(dataset['splits']['train']['files'])
    print(f'Preparing {count} English C4 training shards in {args.data_root}', flush=True)
    manifest, seconds = prepare(args.data_root, dataset, resume=True,
                                tokenizer_threads=args.tokenizer_threads)
    print(f"{manifest['splits']['train']['tokens']:,} training tokens ready in {seconds:.1f}s")
    print(args.data_root / 'manifest.json')


if __name__ == '__main__':
    main()

"""Create a bounded cache without mutating or waiting for the full C4 job."""
from copy import deepcopy
from pathlib import Path
import shutil

from ..corpus import prepare
from ..data import validate_capacity
from ..data_verification import verify_data
from ..run import resolve
from ..utils import file_hash, write
from .plan import digest, read


def import_prefix(source, dest, dataset):
    """Reuse only complete, hash-bound receipts for the identical ordered prefix."""
    state_path = source / '.preparation.json'
    if not state_path.is_file() or dest.exists():
        return
    old = read(state_path)
    state = deepcopy(old)
    selection = state['dataset_config']['splits']['train']
    files = dataset['splits']['train']['files']
    if selection['files'][:len(files)] != files:
        raise ValueError('unexpected full C4 prefix')
    selection['files'] = files
    if (state['dataset_config'] != dataset or state['resolved_revision'] != dataset['revision']
            or state['source_files']):
        raise ValueError('full C4 recipe, tokenizer or revision differs')
    dest.mkdir(parents=True)
    write(dest / '.preparation.json', state)
    for split, settings in dataset['splits'].items():
        for index in range(len(settings['files'])):
            name = f'{split}-{index:05d}.bin'
            receipt = f'.{name}.json'
            if not (source / receipt).is_file():
                break  # Normal preparation fetches missing shards, including tune.
            record = read(source / receipt)
            claimed = record.pop('hash')
            if (claimed != digest(record) or record['binding'] != digest(old)
                    or record['part']['path'] != name):
                raise ValueError(f'invalid completed receipt for {name}')
            shutil.copyfile(source / name, dest / name)
            if file_hash(dest / name) != record['part']['sha256']:
                raise ValueError(f'invalid completed shard {name}')
            # Only the number of trailing train shards differs. prepare() rechecks
            # every copied part and all cumulative counts before publishing.
            record['binding'] = digest(state)
            write(dest / receipt, dict(record, hash=digest(record)))
    shutil.copyfile(source / 'tokenizer.model', dest / 'tokenizer.model')


def prepare_study(source, spec, threads):
    data = Path(spec['data_root'])
    if source == data or data.is_relative_to(source) or source.is_relative_to(data):
        raise ValueError('bounded and full C4 caches must be separate')
    import_prefix(source, data, spec['dataset'])
    prepare(data, spec['dataset'], resume=True, tokenizer_threads=threads)
    cfg = resolve(spec)[1]
    verified = verify_data(data, cfg['dataset'])
    manifest = verified['manifest']
    validate_capacity(cfg, data, verified=verified, required_steps=4400)
    if manifest['resolved_revision'] != cfg['dataset']['revision']:
        raise ValueError('unmatched C4 revision')
    segments = {s: info['tokens'] // 1025 for s, info in manifest['splits'].items()}
    if min(segments[s] for s in ('tune', 'monitor', 'holdout')) < 512:
        raise ValueError('insufficient distinct validation segments')
    return dict(hash=manifest['hash'], segments=segments,
                usable_training_targets=segments['train']//64 * 65536)

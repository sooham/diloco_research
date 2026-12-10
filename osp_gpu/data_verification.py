"""One content verification per launch, followed by file-identity checks.

The receipt is internal launch metadata, not a configuration option or a cache
of approval across runs. Every new/resumed launch hashes the corpus afresh.
Workers reject files whose inode, size, modification time, or change time moves.
"""
import json
from pathlib import Path
import re


def inventory(root, manifest):
    names = ['manifest.json']
    if 'tokenizer' in manifest.get('dataset_config', {}):
        names.append('tokenizer.model')
    for split, info in manifest['splits'].items():
        if split not in ('train', 'monitor', 'tune', 'holdout'):
            raise ValueError('invalid prepared split')
        if manifest.get('format') == 4:
            for part in info['files']:
                if not re.fullmatch(re.escape(split) + r'-[0-9]+\.bin', part['path']):
                    raise ValueError('invalid packed shard path')
                names.append(part['path'])
        else:
            names.append(split + '.bin')
    if len(set(names)) != len(names):
        raise ValueError('duplicate corpus file')
    records = {}
    for name in names:
        stat = (Path(root) / name).stat()
        records[name] = [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]
    return records


def verify_data(root, dataset):
    from .corpus import validate_data
    root = Path(root).expanduser().resolve()
    before = json.loads((root / 'manifest.json').read_text())
    files = inventory(root, before)
    manifest = validate_data(root, dataset)
    if manifest != before or inventory(root, manifest) != files:
        raise ValueError('corpus changed during content verification')
    return {'root': str(root), 'manifest': manifest, 'files': files}


def check_verification(root, receipt, manifest=None):
    root = Path(root).expanduser().resolve()
    if (not isinstance(receipt, dict) or set(receipt) != {'root', 'manifest', 'files'}
            or receipt['root'] != str(root)
            or (manifest is not None and receipt['manifest'] != manifest)
            or inventory(root, receipt['manifest']) != receipt['files']):
        raise ValueError('corpus changed since launch verification')

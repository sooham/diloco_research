"""Prepare immutable UTF-8 byte corpora independently of model context length.

Sources: the historical WikiText recipe, local text/JSONL/Parquet, or explicit
Hugging Face repository shards. JSONL/text (including gzip) stream document by
document. Parquet shards use a temporary local file and bounded record batches.
"""
from contextlib import contextmanager
from hashlib import sha256
import gzip
import io
import itertools
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
import time
from urllib.parse import quote
import urllib.request
from .utils import canonical, file_hash
from .tokenization import tokenizer_config, load_tokenizer, storage_dtype

REVISION = 'b08601e04326c79dfdd32d625aee71d232d685c3'
BASE = f'https://huggingface.co/datasets/Salesforce/wikitext/resolve/{REVISION}/'


def dataset_config(options=None, kind='lm'):
    """Validate a source recipe without opening files or contacting the network.

    Paths are explicit ordered lists, not hidden Hub split/config discovery.
    Ranges refer to document rows across the concatenated ordered file list.
    """
    if options is not None and not isinstance(options, dict):
        raise ValueError('dataset must be a dictionary')
    cfg = json.loads(canonical(options or {'source': 'wikitext' if kind == 'lm' else 'synthetic'}))
    source = cfg.get('source')
    if kind == 'residual':
        if source != 'synthetic' or set(cfg) - {'source', 'train_examples', 'validation_examples'}:
            raise ValueError('residual models require a synthetic dataset')
        cfg.setdefault('train_examples', 4096)
        cfg.setdefault('validation_examples', 1024)
        for key in ('train_examples', 'validation_examples'):
            if type(cfg[key]) is not int or cfg[key] <= 0:
                raise ValueError(key + ' must be positive')
        return cfg
    if source == 'wikitext':
        if set(cfg) != {'source'}:
            raise ValueError('wikitext uses the pinned historical recipe; use explicit shards for other selections')
        return cfg
    allowed = {'source', 'format', 'text_column', 'separator', 'splits', 'tokenizer', 'cache_layout'}
    if 'cache_layout' in cfg and cfg['cache_layout'] not in ('flat', 'sharded'):
        raise ValueError('cache_layout must be flat or sharded')
    if 'tokenizer' in cfg:
        cfg['tokenizer'] = tokenizer_config(cfg['tokenizer'])
    if source == 'huggingface':
        allowed |= {'path', 'revision'}
        if not isinstance(cfg.get('path'), str) or not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', cfg['path']):
            raise ValueError('Hugging Face path must be owner/repository')
        cfg.setdefault('revision', 'main')
        if not isinstance(cfg['revision'], str) or not cfg['revision']:
            raise ValueError('a revision name or commit is required')
    elif source != 'local':
        raise ValueError('dataset source must be wikitext, local, or huggingface')
    if set(cfg) - allowed:
        raise ValueError('unknown dataset keys')
    if cfg.get('format') not in ('text', 'jsonl', 'parquet'):
        raise ValueError('dataset format must be text, jsonl, or parquet')
    cfg.setdefault('text_column', 'text')
    cfg.setdefault('separator', '\n')
    if not isinstance(cfg['text_column'], str) or not cfg['text_column'] or not isinstance(cfg['separator'], str):
        raise ValueError('text_column and separator must be strings')
    splits = cfg.get('splits')
    if (not isinstance(splits, dict) or not {'train', 'monitor'} <= splits.keys()
            or set(splits) - {'train', 'tune', 'monitor', 'holdout'}):
        raise ValueError('dataset splits require train and monitor; tune and holdout are optional')
    for name, split in splits.items():
        if not isinstance(split, dict) or set(split) - {'files', 'offset', 'max_documents', 'max_bytes'}:
            raise ValueError('unknown split keys: ' + name)
        files = split.get('files')
        if not isinstance(files, list) or not files or any(not isinstance(p, str) or not p for p in files):
            raise ValueError('each split needs an ordered, nonempty files list')
        if source == 'local':
            split['files'] = [str(Path(p).expanduser().resolve()) for p in files]
        else:
            for path in files:
                if path.startswith('/') or '..' in PurePosixPath(path).parts or any(c in path for c in '*?[]\\'):
                    raise ValueError('Hub files must be explicit repository-relative paths')
            split['files'] = [str(PurePosixPath(path)) for path in files]
        if len(set(split['files'])) != len(split['files']):
            raise ValueError('duplicate source files within a split')
        split.setdefault('offset', 0)
        split.setdefault('max_documents', None)
        split.setdefault('max_bytes', None)
        if type(split['offset']) is not int or split['offset'] < 0:
            raise ValueError('offset must be nonnegative')
        for key in ('max_documents', 'max_bytes'):
            if split[key] is not None and (type(split[key]) is not int or split[key] <= 0):
                raise ValueError(key + ' must be a positive integer or null')
    # Prevent selecting the same rows for training and monitoring by mistake.
    # Equal ordered file lists may be reused only with disjoint document ranges.
    values = list(splits.values())
    for i, left in enumerate(values):
        for right in values[i + 1:]:
            if not set(left['files']) & set(right['files']):
                continue
            end_left = left['offset'] + left['max_documents'] if left['max_documents'] is not None else float('inf')
            end_right = right['offset'] + right['max_documents'] if right['max_documents'] is not None else float('inf')
            if left['files'] != right['files'] or max(left['offset'], right['offset']) < min(end_left, end_right):
                raise ValueError('dataset splits have overlapping source document ranges')
    return cfg


def _hub_revision(cfg):
    """Resolve a moving revision once; every shard request then uses its commit."""
    revision = cfg['revision']
    if re.fullmatch(r'[0-9a-f]{40}', revision):
        return revision
    url = f"https://huggingface.co/api/datasets/{cfg['path']}/revision/{quote(revision, safe='')}"
    with urllib.request.urlopen(url, timeout=60) as response:
        resolved = json.load(response)['sha']
    if not re.fullmatch(r'[0-9a-f]{40}', resolved):
        raise ValueError('Hub returned an invalid commit identity')
    return resolved


@contextmanager
def _open_source(cfg, path, revision):
    if cfg['source'] == 'local':
        with open(path, 'rb') as handle:
            yield handle
    else:
        url = f"https://huggingface.co/datasets/{cfg['path']}/resolve/{revision}/{quote(path, safe='/')}"
        with urllib.request.urlopen(url, timeout=60) as handle:
            yield handle


def _documents(cfg, path, revision):
    with _open_source(cfg, path, revision) as raw:
        if cfg['format'] == 'parquet':
            import pyarrow.parquet as pq
            # Parquet needs seeking. One shard is staged on disk, never in RAM.
            with tempfile.TemporaryFile() as cached:
                shutil.copyfileobj(raw, cached, 1024 * 1024)
                cached.seek(0)
                for batch in pq.ParquetFile(cached).iter_batches(batch_size=256, columns=[cfg['text_column']]):
                    yield from batch.column(0).to_pylist()
        else:
            binary = gzip.GzipFile(fileobj=raw) if path.endswith('.gz') else raw
            with io.TextIOWrapper(binary, encoding='utf-8') as lines:
                for line in lines:
                    if cfg['format'] == 'text':
                        yield line.rstrip('\r\n')
                    elif line.strip():
                        yield json.loads(line)[cfg['text_column']]


def _write_split(destination, cfg, selection, revision, tokenizer=None):
    """Write only the selected prefix; limits include inter-document separators."""
    rows = itertools.chain.from_iterable(_documents(cfg, path, revision) for path in selection['files'])
    stop = None if selection['max_documents'] is None else selection['offset'] + selection['max_documents']
    selected = itertools.islice(rows, selection['offset'], stop)
    count, size, truncated, tokens = 0, 0, False, 0
    separator = cfg['separator'].encode('utf-8')
    try:
        with destination.open('wb') as output:
            for document in selected:
                if not isinstance(document, str):
                    raise ValueError('text column must contain strings')
                encoded = (separator if count else b'') + document.encode('utf-8')
                remaining = None if selection['max_bytes'] is None else selection['max_bytes'] - size
                if remaining is not None and len(encoded) > remaining:
                    encoded, truncated = encoded[:remaining], True
                if tokenizer is None:
                    output.write(encoded)
                else:
                    import numpy as np
                    ids = tokenizer.encode(encoded.decode('utf-8', errors='ignore'), out_type=int)
                    if cfg['tokenizer']['add_eos']:
                        ids.append(tokenizer.eos_id())
                    output.write(np.asarray(ids, dtype=storage_dtype(cfg)).tobytes())
                    tokens += len(ids)
                count, size = count + 1, size + len(encoded)
                if selection['max_bytes'] is not None and size >= selection['max_bytes']:
                    break
            output.flush()
            os.fsync(output.fileno())
    finally:
        # Close the current HTTP/file generator immediately when a limit ends.
        del selected, rows
    if not size:
        raise ValueError('selected split contains no bytes')
    result = {'rows': count, 'bytes': destination.stat().st_size, 'sha256': file_hash(destination),
              'last_document_truncated': truncated}
    if tokenizer is not None:
        result.update(tokens=tokens, source_utf8_bytes=size)
    return result


def prepare(root, dataset=None, *, resume=False, min_free_bytes=10 * 2**30, tokenizer_threads=None,
            shard_workers=1):
    cfg = dataset_config(dataset)
    if type(shard_workers) is not int or shard_workers < 1:
        raise ValueError('shard_workers must be a positive integer')
    if cfg.get('cache_layout') == 'sharded':
        from .sharded_corpus import prepare_sharded
        return prepare_sharded(root, cfg, resume=resume, min_free_bytes=min_free_bytes,
                               tokenizer_threads=tokenizer_threads, shard_workers=shard_workers)
    if shard_workers != 1:
        raise ValueError('shard_workers requires cache_layout=sharded')
    if tokenizer_threads is not None:
        raise ValueError('--tokenizer-threads requires cache_layout=sharded')
    if resume:
        raise ValueError('--resume-data requires cache_layout=sharded')
    if cfg['source'] == 'wikitext':
        return _prepare_wikitext(root)
    start, root = time.monotonic(), Path(root).expanduser().resolve()
    if (root / 'manifest.json').exists():
        return validate_data(root, cfg), time.monotonic() - start
    if root.exists() and any(root.iterdir()):
        raise ValueError('prepare-data requires an empty directory or a matching complete corpus')
    root.parent.mkdir(parents=True, exist_ok=True)
    revision = _hub_revision(cfg) if cfg['source'] == 'huggingface' else None
    sources = {path: {'sha256': file_hash(path), 'bytes': Path(path).stat().st_size}
               for split in cfg['splits'].values() for path in split['files']} if cfg['source'] == 'local' else {}
    manifest = {'format': 2, 'encoding': 'utf-8-bytes', 'dataset_config': cfg,
                'resolved_revision': revision, 'source_files': sources, 'splits': {}}
    with tempfile.TemporaryDirectory(prefix=root.name + '.prepare-', dir=root.parent) as temporary:
        staging = Path(temporary) / 'corpus'
        staging.mkdir()
        tokenizer = load_tokenizer(cfg['tokenizer'], staging) if 'tokenizer' in cfg else None
        if tokenizer is not None:
            manifest.update(format=3, encoding='sentencepiece-ids', dtype=storage_dtype(cfg))
        for split, selection in cfg['splits'].items():
            manifest['splits'][split] = _write_split(staging / (split + '.bin'), cfg, selection, revision, tokenizer)
        # A changing local source must not silently produce an ambiguous cache.
        if any(file_hash(path) != info['sha256'] for path, info in sources.items()):
            raise ValueError('local source changed during preparation')
        manifest['hash'] = sha256(canonical(manifest)).hexdigest()
        (staging / 'manifest.json').write_bytes(canonical(manifest))
        if root.exists():
            root.rmdir()  # still must be empty
        staging.replace(root)
    return manifest, time.monotonic() - start


def validate_data(root, dataset=None, *, verified=None):
    """Validate corpus identity and bytes without constructing tensors/models."""
    root = Path(root)
    manifest = json.loads((root / 'manifest.json').read_text())
    body = dict(manifest)
    claimed = body.pop('hash')
    if sha256(canonical(body)).hexdigest() != claimed:
        raise ValueError('dataset manifest hash mismatch')
    cfg = dataset_config(dataset)
    if cfg['source'] == 'wikitext':
        if (manifest.get('revision') != REVISION or manifest.get('dataset') != 'Salesforce/wikitext'
                or manifest.get('config') != 'wikitext-2-raw-v1' or set(manifest['splits']) != {'train', 'tune', 'monitor'}):
            raise ValueError('not the requested WikiText corpus')
    elif (manifest.get('format') != (4 if cfg.get('cache_layout') == 'sharded' else (3 if 'tokenizer' in cfg else 2))
          or manifest.get('encoding') != ('sentencepiece-ids' if 'tokenizer' in cfg else 'utf-8-bytes')
          or manifest.get('dataset_config') != cfg or set(manifest['splits']) != set(cfg['splits'])):
        raise ValueError('prepared corpus differs from dataset configuration')
    if verified is not None:
        from .data_verification import check_verification
        check_verification(root, verified, manifest)
    if manifest.get('format') == 4 and manifest.get('dtype') != storage_dtype(cfg):
        raise ValueError('packed storage dtype mismatch')
    if 'tokenizer' in cfg:
        if manifest.get('dtype') != storage_dtype(cfg) or (verified is None and file_hash(root / 'tokenizer.model') != cfg['tokenizer']['sha256']):
            raise ValueError('prepared tokenizer identity mismatch')
    for split, info in manifest['splits'].items():
        if manifest.get('format') == 4:
            files = info.get('files')
            if not isinstance(files, list) or not files:
                raise ValueError('sharded split requires files')
            if len({part['path'] for part in files}) != len(files):
                raise ValueError('duplicate packed shard')
            for part in files:
                if not re.fullmatch(re.escape(split) + r'-[0-9]+\.bin', part['path']):
                    raise ValueError('invalid packed shard path')
                path = root / part['path']
                if (type(part['tokens']) is not int or part['tokens'] < 0
                        or part['tokens'] * int(storage_dtype(cfg)[-1]) != part['bytes']
                        or path.stat().st_size != part['bytes'] or (verified is None and file_hash(path) != part['sha256'])):
                    raise ValueError('packed shard mismatch: ' + part['path'])
            for key in ('tokens', 'bytes', 'rows', 'source_utf8_bytes'):
                if sum(part[key] for part in files) != info[key]:
                    raise ValueError('sharded split totals mismatch')
            continue
        path = root / (split + '.bin')
        if path.stat().st_size != info['bytes'] or (verified is None and file_hash(path) != info['sha256']):
            raise ValueError('dataset bytes mismatch: ' + split)
        if 'tokenizer' in cfg and info.get('tokens', 0) * int(storage_dtype(cfg)[-1]) != info['bytes']:
            raise ValueError('token count differs from packed storage')
    return manifest


def _prepare_wikitext(root):
    """Only train/validation are downloaded. Official test is deliberately absent."""
    import pyarrow.parquet as pq
    start = time.monotonic()
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    if (root / 'manifest.json').exists():
        return validate_data(root, {"source": "wikitext"}), time.monotonic() - start
    manifest = {'dataset': 'Salesforce/wikitext', 'config': 'wikitext-2-raw-v1', 'revision': REVISION,
                'license': ['CC-BY-SA-3.0', 'GFDL'], 'attribution': 'WikiText: Stephen Merity, Caiming Xiong, James Bradbury, Richard Socher; Wikipedia contributors',
                'preprocessing': 'join rows with one newline, UTF-8, validation midpoint row split before joining; segments129 stride129; targets128',
                'test': 'not downloaded or evaluated', 'files': {}, 'splits': {}}
    rows = {}
    for split in ('train', 'validation'):
        name = f'wikitext-2-raw-v1/{split}-00000-of-00001.parquet'
        path = root / (split + '.parquet')
        if not path.exists():
            temporary = path.with_suffix('.partial')
            with urllib.request.urlopen(BASE + name, timeout=60) as response, temporary.open('wb') as out:
                while chunk := response.read(1024 * 1024): out.write(chunk)
            pq.read_metadata(temporary)  # reject incomplete downloads before publishing cache
            temporary.replace(path)
        manifest['files'][split] = {'url': BASE + name, 'sha256': sha256(path.read_bytes()).hexdigest(), 'bytes': path.stat().st_size}
        rows[split] = pq.read_table(path, columns=['text'])['text'].to_pylist()
    midpoint = len(rows['validation']) // 2
    partitions = {'train': rows['train'], 'tune': rows['validation'][:midpoint], 'monitor': rows['validation'][midpoint:]}
    manifest['validation_midpoint_row'] = midpoint
    for split, values in partitions.items():
        raw = '\n'.join(values).encode('utf-8')
        (root / (split + '.bin')).write_bytes(raw)
        manifest['splits'][split] = {'rows': len(values), 'bytes': len(raw), 'sha256': sha256(raw).hexdigest(),
                                     'segments': len(raw) // 129, 'discarded_bytes': len(raw) % 129,
                                     'evaluation_target_bytes': 131072 if split != 'train' else None}
    manifest['hash'] = sha256(canonical(manifest)).hexdigest()
    (root / 'manifest.json').write_bytes(canonical(manifest))
    return manifest, time.monotonic() - start



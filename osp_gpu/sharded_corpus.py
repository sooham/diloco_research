"""Resumable preparation: commit one packed file per source shard.

Only manifest.json makes a corpus trainable. Small per-shard receipts let an
explicit prepare-data --resume-data invocation reuse completed work after an
interruption. The unfinished shard is rebuilt; no second full corpus is copied.
"""
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import time

from .tokenization import load_tokenizer, storage_dtype
from .utils import canonical, file_hash, write


@contextmanager
def preparation_lock(root):
    import fcntl
    with (root / '.prepare.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def check_space(root, minimum, pending=0):
    if shutil.disk_usage(root).free < minimum + pending:
        raise OSError('insufficient free space for corpus preparation; completed shards retained')


def _part(root, name, cfg, selection, source, revision, before, tokenizer, minimum):
    from .corpus import _documents
    import numpy as np
    after = dict(before)
    partial = root / (name + '.partial')
    truncated, done, written_since_check = False, False, 0
    rows = _documents(cfg, source, revision)
    check_space(root, minimum)
    try:
        with partial.open('wb') as output:
            for document in rows:
                after['source_rows'] += 1
                if after['source_rows'] <= selection['offset']:
                    continue
                if not isinstance(document, str):
                    raise ValueError('text column must contain strings')
                raw = ((cfg['separator'] if after['rows'] else '') + document).encode('utf-8')
                if selection['max_bytes'] is not None:
                    remaining = selection['max_bytes'] - after['source_utf8_bytes']
                    if len(raw) > remaining:
                        raw, truncated = raw[:remaining], True
                if tokenizer is None:
                    packed, tokens = raw, len(raw)
                else:
                    ids = tokenizer.encode(raw.decode('utf-8', errors='ignore'), out_type=int)
                    if cfg['tokenizer']['add_eos']:
                        ids.append(tokenizer.eos_id())
                    packed, tokens = np.asarray(ids, dtype=storage_dtype(cfg)).tobytes(), len(ids)
                # Check at least every 8 MiB and before an unusually large write.
                if written_since_check + len(packed) >= 8 * 2**20:
                    check_space(root, minimum, len(packed))
                    written_since_check = 0
                output.write(packed)
                written_since_check += len(packed)
                after['rows'] += 1
                after['tokens'] += tokens
                after['source_utf8_bytes'] += len(raw)
                done = ((selection['max_documents'] is not None and after['rows'] >= selection['max_documents'])
                        or (selection['max_bytes'] is not None and after['source_utf8_bytes'] >= selection['max_bytes']))
                if done:
                    break
            output.flush()
            os.fsync(output.fileno())
    finally:
        rows.close()
    path = root / name
    partial.replace(path)
    info = {'path': name, 'bytes': path.stat().st_size, 'sha256': file_hash(path),
            'tokens': after['tokens'] - before['tokens'], 'rows': after['rows'] - before['rows'],
            'source_utf8_bytes': after['source_utf8_bytes'] - before['source_utf8_bytes'],
            'last_document_truncated': truncated}
    return {'before': before, 'after': after, 'part': info, 'done': done}


def prepare_sharded(root, cfg, *, resume=False, min_free_bytes=10 * 2**30):
    from .corpus import _hub_revision, validate_data
    if type(min_free_bytes) is not int or min_free_bytes < 0:
        raise ValueError('min_free_bytes must be a nonnegative integer')
    started, root = time.monotonic(), Path(root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    with preparation_lock(root):
        if (root / 'manifest.json').exists():
            return validate_data(root, cfg), time.monotonic() - started
        state_path = root / '.preparation.json'
        if state_path.exists():
            if not resume:
                raise ValueError('incomplete corpus: use --resume-data explicitly to reuse completed shards')
            state = json.loads(state_path.read_text())
            if state['dataset_config'] != cfg:
                raise ValueError('preparation recipe changed')
        else:
            if any(p.name != '.prepare.lock' for p in root.iterdir()):
                raise ValueError('new sharded corpus requires an empty directory')
            revision = _hub_revision(cfg) if cfg['source'] == 'huggingface' else None
            sources = {path: {'sha256': file_hash(path), 'bytes': Path(path).stat().st_size}
                       for split in cfg['splits'].values() for path in split['files']} if cfg['source'] == 'local' else {}
            state = {'dataset_config': cfg, 'resolved_revision': revision, 'source_files': sources}
            write(state_path, state)
        for path, info in state['source_files'].items():
            if file_hash(path) != info['sha256']:
                raise ValueError('local source changed since preparation began')
        check_space(root, min_free_bytes)
        binding = sha256(canonical(state)).hexdigest()
        tokenizer = None
        if 'tokenizer' in cfg:
            # On explicit resume, reuse only the exact pinned artifact.
            artifact = root / 'tokenizer.model'
            if artifact.exists():
                if file_hash(artifact) != cfg['tokenizer']['sha256']:
                    raise ValueError('tokenizer artifact changed')
                import sentencepiece as spm
                tokenizer = spm.SentencePieceProcessor(model_file=str(artifact))
                if tokenizer.get_piece_size() != cfg['tokenizer']['vocab_size']:
                    raise ValueError('tokenizer vocabulary mismatch')
            else:
                tokenizer = load_tokenizer(cfg['tokenizer'], root)
        manifest = {'format': 4, 'encoding': 'sentencepiece-ids' if tokenizer else 'utf-8-bytes',
                    'dtype': storage_dtype(cfg), **state, 'splits': {}}
        for split, selection in cfg['splits'].items():
            totals = {'source_rows': 0, 'rows': 0, 'tokens': 0, 'source_utf8_bytes': 0}
            parts = []
            for index, source in enumerate(selection['files']):
                name = f'{split}-{index:05d}.bin'
                receipt_path = root / ('.' + name + '.json')
                if receipt_path.exists():
                    receipt = json.loads(receipt_path.read_text())
                    claimed = receipt.pop('hash')
                    if sha256(canonical(receipt)).hexdigest() != claimed:
                        raise ValueError('shard receipt hash mismatch')
                    info = receipt['part']
                    if (receipt['binding'] != binding or receipt['before'] != totals or info['path'] != name
                            or (root / name).stat().st_size != info['bytes'] or file_hash(root / name) != info['sha256']):
                        raise ValueError('committed shard changed; refusing to reuse it')
                else:
                    receipt = _part(root, name, cfg, selection, source, state['resolved_revision'],
                                    totals, tokenizer, min_free_bytes)
                    receipt['binding'] = binding
                    write(receipt_path, {**receipt, 'hash': sha256(canonical(receipt)).hexdigest()})
                totals = receipt['after']
                parts.append(receipt['part'])
                if receipt['done']:
                    break
            if not totals['tokens']:
                raise ValueError('selected split contains no token IDs')
            manifest['splits'][split] = {**totals, 'bytes': sum(p['bytes'] for p in parts),
                                        'last_document_truncated': parts[-1]['last_document_truncated'], 'files': parts}
        if any(file_hash(path) != info['sha256'] for path, info in state['source_files'].items()):
            raise ValueError('local source changed during preparation')
        manifest['hash'] = sha256(canonical(manifest)).hexdigest()
        write(root / 'manifest.json', manifest)
    return manifest, time.monotonic() - started

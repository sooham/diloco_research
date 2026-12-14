"""Resumable preparation: commit one packed file per source shard.

Only manifest.json makes a corpus trainable. Small per-shard receipts let an
explicit prepare-data --resume-data invocation reuse completed work after an
interruption. The unfinished shard is rebuilt; no second full corpus is copied.
"""
from contextlib import contextmanager, ExitStack
from hashlib import sha256
from http.client import IncompleteRead
from itertools import chain
import json
import os
from pathlib import Path
import shutil
import sys
import time
from urllib.error import HTTPError, URLError

from .tokenization import load_tokenizer, storage_dtype
from .utils import canonical, file_hash, write


TOKENIZER_BATCH_DOCS = 1024
TOKENIZER_BATCH_BYTES = 4 * 2**20


@contextmanager
def preparation_lock(root):
    import fcntl
    with (root / '.prepare.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def check_space(root, minimum, pending=0):
    if shutil.disk_usage(root).free < minimum + pending:
        raise OSError('insufficient free space for corpus preparation; completed shards retained')


def _pack_documents(raw_documents, tokenizer, cfg, threads):
    """Batch only the selected text. SentencePiece returns IDs in input order."""
    if tokenizer is None:
        for raw in raw_documents:
            yield raw, len(raw)
        return

    import numpy as np
    dtype = storage_dtype(cfg)
    batch, size = [], 0

    def encode():
        sequences = tokenizer.encode(batch, out_type=int, add_eos=cfg['tokenizer']['add_eos'],
                                     num_threads=min(threads, len(batch)))
        count = sum(map(len, sequences))
        ids = np.fromiter(chain.from_iterable(sequences), dtype=dtype, count=count)
        return ids.tobytes(), count

    for raw in raw_documents:
        # Never split a document for batching. An oversized one runs alone.
        if batch and (len(batch) >= TOKENIZER_BATCH_DOCS or size + len(raw) > TOKENIZER_BATCH_BYTES):
            yield encode()
            batch.clear()
            size = 0
        batch.append(raw.decode('utf-8', errors='ignore'))
        size += len(raw)
    if batch:
        yield encode()


def _part(root, name, cfg, selection, source, revision, before, tokenizer, minimum, threads):
    from .corpus import _documents
    after = dict(before)
    partial = root / (name + '.partial')
    truncated, done, written_since_check = False, False, 0
    rows = _documents(cfg, source, revision)

    def selected_documents():
        nonlocal truncated, done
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
            after['rows'] += 1
            after['source_utf8_bytes'] += len(raw)
            yield raw
            done = ((selection['max_documents'] is not None and after['rows'] >= selection['max_documents'])
                    or (selection['max_bytes'] is not None and after['source_utf8_bytes'] >= selection['max_bytes']))
            if done:
                break

    check_space(root, minimum)
    try:
        with partial.open('wb') as output:
            for packed, tokens in _pack_documents(selected_documents(), tokenizer, cfg, threads):
                # Check at least every 8 MiB and before an unusually large write.
                if written_since_check + len(packed) >= 8 * 2**20:
                    check_space(root, minimum, len(packed))
                    written_since_check = 0
                output.write(packed)
                written_since_check += len(packed)
                after['tokens'] += tokens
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


def _train_part(root, cfg, index, revision, prefix, minimum, threads):
    """Pack an uncapped training shard after a nonempty prefix, in a CPU process."""
    selection = cfg['splits']['train']
    name = f'train-{index:05d}.bin'
    tokenizer = None
    if 'tokenizer' in cfg:
        import sentencepiece as spm
        tokenizer = spm.SentencePieceProcessor(model_file=str(root / 'tokenizer.model'))
    for attempt in range(5):
        try:
            return _part(root, name, cfg, selection, selection['files'][index], revision,
                         prefix, tokenizer, minimum, threads)['part']
        except (URLError, ConnectionError, TimeoutError, IncompleteRead, EOFError) as exc:
            if (cfg['source'] != 'huggingface' or attempt == 4 or
                    (isinstance(exc, HTTPError) and exc.code < 500 and exc.code not in (408, 429))):
                raise
            delay = 5 * 2**attempt
            print(f'{name} interrupted ({type(exc).__name__}), retrying in {delay}s',
                  file=sys.stderr, flush=True)
            time.sleep(delay)


def _parallel_train(root, cfg, start, revision, prefix, minimum, threads, workers):
    """Bound work ahead of the ordered receipt writer, even if an early file stalls."""
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing

    count = len(cfg['splits']['train']['files'])
    pending = {}
    with ProcessPoolExecutor(max_workers=min(workers, count - start),
                             mp_context=multiprocessing.get_context('spawn')) as pool:
        for index in range(start, count):
            if (root / f'.train-{index:05d}.bin.json').exists():
                continue
            pending[index] = pool.submit(_train_part, root, cfg, index, revision,
                                         prefix, minimum, threads)
            if len(pending) >= 2 * workers:
                yield pending.pop(next(iter(pending))).result()
        for future in pending.values():
            yield future.result()


def prepare_sharded(root, cfg, *, resume=False, min_free_bytes=10 * 2**30, tokenizer_threads=None,
                    shard_workers=1):
    from .corpus import _hub_revision, validate_data
    if type(min_free_bytes) is not int or min_free_bytes < 0:
        raise ValueError('min_free_bytes must be a nonnegative integer')
    # Execution settings stay out of the corpus identity and resume receipts.
    if tokenizer_threads is not None:
        if type(tokenizer_threads) is not int or tokenizer_threads < 1:
            raise ValueError('tokenizer_threads must be a positive integer')
        if 'tokenizer' not in cfg:
            raise ValueError('--tokenizer-threads requires a SentencePiece tokenizer')
    started, root = time.monotonic(), Path(root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    with preparation_lock(root), ExitStack() as resources:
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
            if tokenizer_threads is None:
                cpus = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count()
                tokenizer_threads = min(12, cpus or 1)
            print(f'SentencePiece tokenization (CPU thread limit {tokenizer_threads}, '
                  f'batch limit {TOKENIZER_BATCH_DOCS} documents)', file=sys.stderr, flush=True)
        manifest = {'format': 4, 'encoding': 'sentencepiece-ids' if tokenizer else 'utf-8-bytes',
                    'dtype': storage_dtype(cfg), **state, 'splits': {}}
        for split, selection in cfg['splits'].items():
            totals = {'source_rows': 0, 'rows': 0, 'tokens': 0, 'source_utf8_bytes': 0}
            parts = []
            parallel = (split == 'train' and shard_workers > 1 and selection['offset'] == 0
                        and selection['max_documents'] is None and selection['max_bytes'] is None)
            jobs = None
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
                    # Earlier nonempty rows guarantee the same separator at every
                    # later boundary. Only the parent commits cumulative counts.
                    if parallel and totals['rows']:
                        if jobs is None:
                            jobs = _parallel_train(root, cfg, index, state['resolved_revision'], totals,
                                                   min_free_bytes, tokenizer_threads, shard_workers)
                            resources.callback(jobs.close)
                        info = next(jobs)
                        if info['path'] != name:
                            raise ValueError('unexpected parallel shard order')
                        after = dict(totals)
                        for key in ('rows', 'tokens', 'source_utf8_bytes'):
                            after[key] += info[key]
                        after['source_rows'] += info['rows']
                        receipt = dict(before=totals, after=after, part=info, done=False)
                    else:
                        receipt = _part(root, name, cfg, selection, source, state['resolved_revision'],
                                        totals, tokenizer, min_free_bytes, tokenizer_threads)
                    receipt['binding'] = binding
                    write(receipt_path, {**receipt, 'hash': sha256(canonical(receipt)).hexdigest()})
                    if parallel:
                        print(f"Committed train shard {index+1}/{len(selection['files'])} "
                              f"({receipt['after']['tokens']:,} tokens, {time.monotonic()-started:.1f}s)",
                              file=sys.stderr, flush=True)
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

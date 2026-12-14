"""Small local fixtures for large-corpus mechanics; never fetch C4."""
import copy
import io
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from osp_gpu import corpus
from osp_gpu.data import Stream
from osp_gpu.data_verification import verify_data
from osp_gpu.sharded_corpus import _pack_documents
from osp_gpu.token_stream import ShardedSegments
from osp_gpu.utils import file_hash


def recipe(root):
    for index, rows in enumerate((['zero', 'one', 'two café'], ['three', 'four', 'five'],
                                  ['monitor fixture'] * 40)):
        (root / f'{index}.txt').write_text('\n'.join(rows) + '\n')
    return {'source': 'local', 'format': 'text', 'separator': '|', 'splits': {
        'train': {'files': [str(root / '0.txt'), str(root / '1.txt')]},
        'monitor': {'files': [str(root / '2.txt')]}}}


def sentencepiece_recipe(root):
    import sentencepiece as spm
    cfg = recipe(root)
    spm.SentencePieceTrainer.train(input=','.join(str(root / f'{i}.txt') for i in range(3)),
        model_prefix=str(root / 'sp'), vocab_size=40, hard_vocab_limit=False,
        minloglevel=2, num_threads=1, shuffle_input_sentence=False)
    artifact = root / 'sp.model'
    tokenizer = spm.SentencePieceProcessor(model_file=str(artifact))
    cfg['tokenizer'] = {'type': 'sentencepiece', 'url': 'https://example.invalid/sp.model',
        'sha256': file_hash(artifact), 'vocab_size': tokenizer.get_piece_size(), 'add_eos': True}
    return cfg, artifact, tokenizer


class ShardedData(unittest.TestCase):
    def test_parallel_shards_match_serial_including_empty_boundaries(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cfg = {**recipe(root), 'cache_layout': 'sharded'}
            files = []
            for i, text in enumerate(('', 'café\n', '', 'two\nthree\n', 'four\n', '五\n', 'last\n')):
                path = root / f'train{i}.txt'
                path.write_text(text)
                files.append(str(path))
            cfg['splits']['train']['files'] = files
            baseline, _ = corpus.prepare(root / 'serial', cfg, min_free_bytes=0)
            parallel, _ = corpus.prepare(root / 'parallel', cfg, min_free_bytes=0, shard_workers=2)
            self.assertEqual(baseline, parallel)
            self.assertEqual(corpus.validate_data(root / 'parallel', cfg), baseline)
            for path in (root / 'serial').glob('.train-*.json'):
                self.assertEqual(path.read_bytes(), (root / 'parallel' / path.name).read_bytes())
            cfg['splits']['train'].update(offset=1, max_documents=3)
            with patch('osp_gpu.sharded_corpus._parallel_train', side_effect=AssertionError):
                limited, _ = corpus.prepare(root / 'limited', cfg, min_free_bytes=0, shard_workers=2)
            self.assertEqual(limited['splits']['train']['rows'], 3)

    @unittest.skipUnless(importlib.util.find_spec('sentencepiece'), 'optional SentencePiece is not installed')
    def test_parallel_tokenizer_resumes_serial_receipts(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cfg, artifact, _ = sentencepiece_recipe(root)
            cfg['cache_layout'] = 'sharded'
            for index in range(3, 8):
                path = root / f'{index}.txt'
                path.write_text('one\ntwo café\n' * index)
                cfg['splits']['train']['files'].append(str(path))
            cache = root / 'resume'
            original = corpus._documents
            def interrupt(options, path, revision):
                if path.endswith('/1.txt'):
                    raise OSError('interrupted')
                yield from original(options, path, revision)
            with patch('osp_gpu.tokenization.urllib.request.urlopen', return_value=io.BytesIO(artifact.read_bytes())), \
                 patch('osp_gpu.corpus._documents', side_effect=interrupt), self.assertRaises(OSError):
                corpus.prepare(cache, cfg, min_free_bytes=0)
            first = cache / 'train-00000.bin'
            mtime = first.stat().st_mtime_ns
            resumed, _ = corpus.prepare(cache, cfg, resume=True, min_free_bytes=0,
                                        tokenizer_threads=2, shard_workers=2)
            self.assertEqual(first.stat().st_mtime_ns, mtime)
            with patch('osp_gpu.tokenization.urllib.request.urlopen', return_value=io.BytesIO(artifact.read_bytes())):
                serial, _ = corpus.prepare(root / 'serial', cfg, min_free_bytes=0, tokenizer_threads=1)
            self.assertEqual(resumed, serial)
            self.assertEqual(corpus.validate_data(cache, cfg), serial)

    def test_native_threads_preserve_order_and_bound_batches(self):
        cfg = {'tokenizer': {'vocab_size': 100000, 'add_eos': False}}
        tokenizer = Mock()
        tokenizer.encode.side_effect = lambda batch, **kw: [[70000 + int(s)] for s in batch]
        docs = [b'0', b'1', b'2', b'3333', b'4', b'5', b'6', b'7']
        with patch('osp_gpu.sharded_corpus.TOKENIZER_BATCH_DOCS', 3), \
             patch('osp_gpu.sharded_corpus.TOKENIZER_BATCH_BYTES', 3):
            parts = list(_pack_documents(docs, tokenizer, cfg, 2))
        self.assertEqual([n for _, n in parts], [3, 1, 3, 1])
        ids = np.frombuffer(b''.join(data for data, _ in parts), dtype='<u4')
        self.assertEqual(ids.tolist(), [70000 + int(s) for s in docs])
        calls = tokenizer.encode.call_args_list
        self.assertEqual([c.kwargs['num_threads'] for c in calls], [2, 1, 2, 1])
        self.assertTrue(all(not c.kwargs['add_eos'] for c in calls))

    def test_thread_option_validation_precedes_any_writes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cfg = {**recipe(root), 'cache_layout': 'sharded'}
            for count in (0, -1, 1.5, True):
                with self.assertRaisesRegex(ValueError, 'positive integer'):
                    corpus.prepare(root / 'cache', cfg, shard_workers=count)
                with self.assertRaisesRegex(ValueError, 'positive integer'):
                    corpus.prepare(root / 'cache', cfg, tokenizer_threads=count)
            with self.assertRaisesRegex(ValueError, 'SentencePiece'):
                corpus.prepare(root / 'cache', cfg, tokenizer_threads=2)
            self.assertFalse((root / 'cache').exists())

    def test_identical_ids_across_layouts_limits_and_contexts(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for i, limits in enumerate(({}, {'offset': 2, 'max_documents': 3}, {'offset': 1, 'max_bytes': 19})):
                cfg = recipe(root)
                cfg['splits']['train'].update(limits)
                flat, sharded = root / f'flat{i}', root / f'sharded{i}'
                corpus.prepare(flat, cfg)
                sharded_cfg = {**cfg, 'cache_layout': 'sharded'}
                manifest, _ = corpus.prepare(sharded, sharded_cfg, min_free_bytes=0)
                joined = b''.join((sharded / part['path']).read_bytes() for part in manifest['splits']['train']['files'])
                self.assertEqual(joined, (flat / 'train.bin').read_bytes())
                for context in (2, 4):
                    options = dict(kind='lm', seed=4, model={'block_size': context}, num_workers=1, batch_size=1)
                    left, right = Stream(root=flat, dataset=cfg, **options), Stream(root=sharded, dataset=sharded_cfg, **options)
                    for step in (0, 1, 7):
                        for a, b in zip(left.batch_for(step, 0), right.batch_for(step, 0)):
                            self.assertTrue(torch.equal(a, b))
                    self.assertEqual(sum(y.numel() for _, y in right.evaluation_batches('monitor', 3)), 3 * context)

    def test_resume_reuses_finished_shard_and_preserves_revision(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cfg = {**recipe(root), 'cache_layout': 'sharded'}
            original = corpus._documents
            def interrupted(options, path, revision):
                if path.endswith('1.txt'):
                    raise OSError('simulated connection interruption')
                yield from original(options, path, revision)
            cache = root / 'cache'
            with patch('osp_gpu.corpus._documents', side_effect=interrupted), self.assertRaises(OSError):
                corpus.prepare(cache, cfg, min_free_bytes=0)
            self.assertTrue((cache / '.train-00000.bin.json').exists())
            self.assertFalse((cache / 'manifest.json').exists())
            with self.assertRaisesRegex(ValueError, 'resume-data'):
                corpus.prepare(cache, cfg, min_free_bytes=0)
            def resumed(options, path, revision):
                if path.endswith('0.txt'):
                    raise AssertionError('completed shard was downloaded/tokenized again')
                yield from original(options, path, revision)
            with patch('osp_gpu.corpus._documents', side_effect=resumed):
                manifest, _ = corpus.prepare(cache, cfg, resume=True, min_free_bytes=0)
            self.assertEqual(manifest['splits']['train']['rows'], 6)
            corpus.validate_data(cache, cfg)

    def test_low_disk_and_changed_recipe_stop_preparation(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cfg = {**recipe(root), 'cache_layout': 'sharded'}
            cache = root / 'cache'
            from collections import namedtuple
            usage = namedtuple('Usage', 'total used free')(100, 100, 0)
            with patch('osp_gpu.sharded_corpus.shutil.disk_usage', return_value=usage), self.assertRaises(OSError):
                corpus.prepare(cache, cfg, min_free_bytes=1)
            self.assertFalse((cache / 'manifest.json').exists())
            changed = copy.deepcopy(cfg)
            changed['separator'] = '\n'
            with self.assertRaisesRegex(ValueError, 'recipe changed'):
                corpus.prepare(cache, changed, resume=True, min_free_bytes=0)

    def test_receipt_corruption_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cfg = {**recipe(root), 'cache_layout': 'sharded'}
            original = corpus._documents
            def interrupted(options, path, revision):
                if path.endswith('1.txt'):
                    raise OSError('interrupted')
                yield from original(options, path, revision)
            cache = root / 'cache'
            with patch('osp_gpu.corpus._documents', side_effect=interrupted), self.assertRaises(OSError):
                corpus.prepare(cache, cfg, min_free_bytes=0)
            path = cache / '.train-00000.bin.json'
            receipt = json.loads(path.read_text())
            receipt['after']['rows'] += 1
            path.write_text(json.dumps(receipt))
            with self.assertRaisesRegex(ValueError, 'receipt hash'):
                corpus.prepare(cache, cfg, resume=True, min_free_bytes=0)

    def test_uint32_cross_shard_reader_has_bounded_mappings(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            full = np.arange(31, dtype='<u4') + 100000
            parts, start = [], 0
            for i, count in enumerate((1, 3, 5, 22)):
                name = f'train-{i:05d}.bin'
                full[start:start + count].tofile(root / name)
                parts.append({'path': name, 'tokens': count})
                start += count
            view = ShardedSegments(root, parts, '<u4', 10, max_open=2)
            np.testing.assert_array_equal(view[np.array([2, 0, 2])], full[:30].reshape(3, 10)[[2, 0, 2]])
            self.assertLessEqual(len(view.maps), 2)

    @unittest.skipUnless(importlib.util.find_spec('sentencepiece'), 'optional SentencePiece is not installed')
    def test_sentencepiece_shards_match_flat_ids_and_eos(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cfg, artifact, tokenizer = sentencepiece_recipe(root)
            outputs = []
            for layout in ('flat', 'sharded'):
                options = {**cfg, 'cache_layout': layout}
                with patch('osp_gpu.tokenization.urllib.request.urlopen', return_value=io.BytesIO(artifact.read_bytes())):
                    manifest, _ = corpus.prepare(root / layout, options, min_free_bytes=0)
                if layout == 'flat':
                    outputs.append((root / layout / 'train.bin').read_bytes())
                else:
                    outputs.append(b''.join((root / layout / p['path']).read_bytes() for p in manifest['splits']['train']['files']))
            self.assertEqual(outputs[0], outputs[1])
            self.assertEqual(int((np.frombuffer(outputs[1], dtype='<u2') == tokenizer.eos_id()).sum()), 6)

    @unittest.skipUnless(importlib.util.find_spec('sentencepiece'), 'optional SentencePiece is not installed')
    def test_sentencepiece_resume_can_change_thread_count(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            options, artifact, tokenizer = sentencepiece_recipe(root)
            options['cache_layout'] = 'sharded'
            # A partial UTF-8 code point at the byte cap and a separator across
            # the shard boundary must produce the same IDs at any thread count.
            (root / '1.txt').write_text('three\nfour café\nunused\n')
            options['splits']['train'].update(offset=1, max_bytes=len('one|two café|three|four caf'.encode()) + 1)
            original = corpus._documents
            def interrupted(config, path, revision):
                if path.endswith('1.txt'):
                    raise OSError('interrupted')
                yield from original(config, path, revision)
            cache = root / 'resumed'
            with patch('osp_gpu.tokenization.urllib.request.urlopen', return_value=io.BytesIO(artifact.read_bytes())), \
                 patch('osp_gpu.corpus._documents', side_effect=interrupted), self.assertRaises(OSError):
                corpus.prepare(cache, options, min_free_bytes=0, tokenizer_threads=1)
            resumed, _ = corpus.prepare(cache, options, min_free_bytes=0, resume=True, tokenizer_threads=4)
            with patch('osp_gpu.tokenization.urllib.request.urlopen', return_value=io.BytesIO(artifact.read_bytes())):
                serial, _ = corpus.prepare(root / 'serial', options, min_free_bytes=0, tokenizer_threads=1)
            self.assertEqual(resumed, serial)
            train = resumed['splits']['train']
            self.assertTrue(train['last_document_truncated'])
            expected = []
            for text in ('one', '|two café', '|three', '|four caf'):
                expected.extend(tokenizer.encode(text) + [tokenizer.eos_id()])
            packed = b''.join((cache / p['path']).read_bytes() for p in train['files'])
            self.assertEqual(packed, np.asarray(expected, dtype='<u2').tobytes())

    def test_one_hash_pass_and_changed_file_detection(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cfg = {**recipe(root), 'cache_layout': 'sharded'}
            cache = root / 'cache'
            manifest, _ = corpus.prepare(cache, cfg, min_free_bytes=0)
            with patch('osp_gpu.corpus.file_hash', wraps=file_hash) as hashed:
                proof = verify_data(cache, cfg)
                self.assertEqual(hashed.call_count, 3)
                stream = Stream('lm', 0, cache, dataset=cfg, model={'block_size': 2},
                                num_workers=1, batch_size=1, verified_data=proof)
                stream.batch_for(0, 0)
                list(stream.evaluation_batches('monitor', 2))
                self.assertEqual(hashed.call_count, 3)
            part = cache / manifest['splits']['train']['files'][0]['path']
            before = part.stat()
            data = bytearray(part.read_bytes()); data[0] ^= 1
            part.write_bytes(data)
            os.utime(part, ns=(before.st_atime_ns, before.st_mtime_ns))
            with self.assertRaisesRegex(ValueError, 'changed since launch'):
                stream.batch_for(1, 0)
            with self.assertRaises(ValueError):
                verify_data(cache, cfg)

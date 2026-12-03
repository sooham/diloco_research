"""Data-only tests: local/mocked sources and tensors, never neural networks."""
import copy
import gzip
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from osp_gpu.config import configuration
from osp_gpu.corpus import prepare, validate_data, dataset_config
from osp_gpu.data import Stream, data_identity, validate_capacity


def local_recipe(root, form='text'):
    return {'source': 'local', 'format': form, 'splits': {
        'train': {'files': [str(root / 'train.txt')]},
        'monitor': {'files': [str(root / 'monitor.txt')]}}}


class Data(unittest.TestCase):
    def test_one_corpus_serves_different_contexts_and_worker_counts(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'train.txt').write_text('abcéDEFG\n' * 1000)
            (root / 'monitor.txt').write_text('monitor12345\n' * 100)
            recipe = local_recipe(root)
            corpus = root / 'prepared'
            manifest, _ = prepare(corpus, recipe)
            identity = manifest['hash']
            for context, workers, batch in [(1, 1, 3), (17, 3, 2), (257, 5, 1)]:
                with self.subTest(context=context, workers=workers):
                    cfg = configuration('lm', 'R', model={'block_size': context}, workers=workers,
                                        batch_size=batch, dataset=recipe, evaluation_segments=3, evaluation_batch_size=2)
                    validate_capacity(cfg, corpus)
                    stream = Stream.from_config(cfg, corpus)
                    self.assertIsInstance(stream.splits['train'], np.memmap)
                    ids = [stream.ids(0, rank).tolist() for rank in range(workers)]
                    self.assertEqual(len({i for part in ids for i in part}), workers * batch)
                    x, y = stream.batch_for(0, workers - 1)
                    self.assertEqual(tuple(x.shape), (batch, context))
                    self.assertTrue(torch.equal(x[:, 1:], y[:, :-1]))
                    self.assertEqual(sum(y.numel() for _, y in stream.evaluation_batches('monitor', 3)), 3 * context)
                    self.assertEqual(data_identity('lm', corpus, dataset=recipe), identity)
            prepare(corpus, recipe)  # idempotent cache reuse
            with patch('torch.nn.Module.__init__', side_effect=AssertionError('no models')):
                validate_data(corpus, recipe)

    def test_source_selection_limits_and_cache_identity(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rows = [{'body': 'document-' + str(i)} for i in range(12)]
            source = root / 'rows.jsonl.gz'
            with gzip.open(source, 'wt', encoding='utf-8') as out:
                out.write('\n'.join(json.dumps(row) for row in rows))
            cfg = {'source': 'local', 'format': 'jsonl', 'text_column': 'body', 'separator': '|',
                   'splits': {'train': {'files': [str(source)], 'max_documents': 5},
                              'monitor': {'files': [str(source)], 'offset': 5, 'max_documents': 4, 'max_bytes': 15}}}
            manifest, _ = prepare(root / 'cache', cfg)
            self.assertEqual((root / 'cache/train.bin').read_bytes(), '|'.join(r['body'] for r in rows[:5]).encode())
            self.assertEqual((root / 'cache/monitor.bin').stat().st_size, 15)
            self.assertTrue(manifest['splits']['monitor']['last_document_truncated'])
            changed = copy.deepcopy(cfg)
            changed['separator'] = '\n'
            with self.assertRaises(ValueError):
                prepare(root / 'cache', changed)
            (root / 'cache/train.bin').write_bytes(b'tampered')
            with self.assertRaises(ValueError):
                validate_data(root / 'cache', cfg)

    def test_invalid_and_overlapping_splits_rejected(self):
        cfg = {'source': 'local', 'format': 'text', 'splits': {
            'train': {'files': ['same.txt'], 'max_documents': 10},
            'monitor': {'files': ['same.txt'], 'offset': 9}}}
        with self.assertRaises(ValueError):
            dataset_config(cfg)
        cfg['splits']['monitor']['offset'] = 10
        dataset_config(cfg)
        for key, value in [('max_documents', 0), ('max_bytes', -1), ('offset', True)]:
            bad = copy.deepcopy(cfg)
            bad['splits']['train'][key] = value
            with self.assertRaises(ValueError):
                dataset_config(bad)
        with self.assertRaises(ValueError):
            dataset_config({'source': 'huggingface', 'path': 'allenai/c4', 'format': 'jsonl',
                            'splits': {'train': {'files': ['../a']}, 'monitor': {'files': ['b']}}})

    def test_hub_streams_pinned_shards_and_stops_at_document_limit(self):
        revision = 'a' * 40
        cfg = {'source': 'huggingface', 'path': 'allenai/c4', 'revision': 'main', 'format': 'jsonl',
               'splits': {'train': {'files': ['en/train.json.gz'], 'max_documents': 2},
                          'monitor': {'files': ['en/validation.json.gz'], 'max_documents': 1}}}
        # Invalid third row proves that the document bound stops parsing immediately.
        train = gzip.compress(b'{"text":"alpha"}\n{"text":"beta"}\nnot-json\n')
        monitor = gzip.compress(b'{"text":"monitor"}\nnot-json\n')
        urls = []
        def open_url(url, timeout):
            urls.append(url)
            if '/api/datasets/' in url:
                return io.BytesIO(json.dumps({'sha': revision}).encode())
            self.assertIn('/resolve/' + revision + '/', url)
            return io.BytesIO(monitor if 'validation' in url else train)
        with tempfile.TemporaryDirectory() as folder, patch('osp_gpu.corpus.urllib.request.urlopen', side_effect=open_url):
            manifest, _ = prepare(Path(folder) / 'data', cfg)
            self.assertEqual(manifest['resolved_revision'], revision)
            self.assertEqual(manifest['splits']['train']['rows'], 2)
            self.assertEqual((Path(folder) / 'data/train.bin').read_bytes(), b'alpha\nbeta')
            self.assertEqual(len(urls), 3)
            # Reuse is offline and remains pinned even if the Hub branch has moved.
            prepare(Path(folder) / 'data', cfg)
            self.assertEqual(len(urls), 3)

    def test_full_and_block_sampler_cover_epoch_without_worker_duplicates(self):
        for block_size in (None, 1, 7, 1000):
            with self.subTest(block_size=block_size):
                options = dict(kind='residual', seed=7, num_workers=3, batch_size=2,
                               dataset={'source': 'synthetic', 'train_examples': 120, 'validation_examples': 11},
                               shuffle_block_segments=block_size)
                stream, repeated = Stream(**options), Stream(**options)
                indices = [int(i) for step in range(20) for rank in range(3) for i in stream.ids(step, rank)]
                self.assertEqual(sorted(indices), list(range(120)))
                self.assertEqual(indices, [int(i) for step in range(20) for rank in range(3) for i in repeated.ids(step, rank)])
                # A resumed sampler can seek directly to a batch, without replaying its epoch.
                self.assertTrue(torch.equal(stream.ids(43, 2), Stream(**options).ids(43, 2)))
                if block_size is not None:
                    self.assertLessEqual(len(stream.block_cache), 2)
                    self.assertTrue(all(v.numel() <= block_size for v in stream.block_cache.values()))

    def test_custom_residual_shapes_and_capacity(self):
        cfg = configuration('residual', workers=2, batch_size=3,
            model={'input_dim': 7, 'output_dim': 5, 'n_layer': 2, 'n_embd': 11},
            dataset={'source': 'synthetic', 'train_examples': 20, 'validation_examples': 9}, evaluation_batch_size=4)
        stream = Stream.from_config(cfg)
        x, y = stream.batch_for(0, 1)
        self.assertEqual(tuple(x.shape), (3, 7))
        self.assertTrue(bool(((0 <= y) & (y < 5)).all()))
        self.assertEqual(sum(y.numel() for _, y in stream.evaluation_batches('validation')), 9)
        self.assertEqual(stream.manifest['hash'], data_identity('residual', None, model=cfg['model'], dataset=cfg['dataset']))
        cfg['batch_size'] = 11
        with self.assertRaises(ValueError):
            validate_capacity(cfg, None)

    @unittest.skipUnless(importlib.util.find_spec('pyarrow'), 'optional PyArrow is not installed')
    def test_parquet_source(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for split in ('train', 'monitor'):
                pq.write_table(pa.table({'text': ['one', 'two', 'three']}), root / (split + '.txt'))
            prepare(root / 'cache', local_recipe(root, 'parquet'))
            self.assertEqual((root / 'cache/train.bin').read_bytes(), b'one\ntwo\nthree')

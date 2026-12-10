"""Comparison-generation checks and an opt-in tiny supervised data-path test."""
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
import unittest

from osp_gpu.comparison import specifications, generate
from osp_gpu.config import configuration
from osp_gpu.corpus import prepare
from osp_gpu.data import validate_capacity
from osp_gpu.run import launch


class Comparison(unittest.TestCase):
    def test_full_c4_matrix_is_common_and_has_separate_validation_shards(self):
        specs = specifications('full', 88000, 900000, '/workspace/proposed-full-c4')
        first = specs['R']
        for arm, spec in specs.items():
            self.assertEqual(spec['model'], first['model'])
            self.assertEqual(spec['dataset'], first['dataset'])
            self.assertEqual(spec['training']['batch_size'], 512)
            self.assertEqual(spec['training']['lr_schedule']['warmup_steps'], 1000)
            self.assertFalse(spec['run']['allow_data_reuse'])
            self.assertEqual(spec['execution']['gradient_backend'], 'ddp' if arm == 'R' else 'manual')
        splits = first['dataset']['splits']
        self.assertEqual(len(set(splits['train']['files'])), 1024)
        self.assertIsNone(splits['train']['max_bytes'])
        self.assertEqual(len({p for name in ('monitor', 'tune', 'holdout') for p in splits[name]['files']}), 3)

    def test_larger_architecture_counts_and_balanced_fixed_assignment(self):
        for scale in ('150M', '400M'):
            specs = specifications('screening', 400, 3600, '/workspace/proposed-data', model_scale=scale)
            self.assertEqual(specs['R']['model']['n_layer'], 12)
            holders = specs['C50']['experiment']['assignment']['block_holders']
            self.assertEqual([sum(rank in h for h in holders) for rank in (0, 1)], [7, 7])
            self.assertEqual(holders[0], [0, 1])
            self.assertEqual(holders[-1], [0, 1])

    def test_generation_is_metadata_only_and_does_not_overwrite_freeze(self):
        with tempfile.TemporaryDirectory() as folder:
            root = generate(folder, stage='screening', steps=400, seconds=3600,
                            data_root='/workspace/not-downloaded')
            manifest = json.loads((root / 'comparison.json').read_text())
            for name, expected in manifest['files'].items():
                self.assertEqual(sha256((root / name).read_bytes()).hexdigest(), expected)
            with self.assertRaises(ValueError):
                generate(folder, stage='screening', steps=400, seconds=3600, data_root='/workspace/not-downloaded')

    def test_data_reuse_can_be_rejected_before_launch(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for split in ('train', 'monitor'):
                (root / (split + '.txt')).write_text('a small corpus\n' * 10)
            dataset = {'source': 'local', 'format': 'text', 'splits': {
                split: {'files': [str(root / (split + '.txt'))]} for split in ('train', 'monitor')}}
            prepare(root / 'cache', dataset)
            cfg = configuration('lm', workers=2, batch_size=2, evaluation_segments=2,
                                model={'block_size': 7}, dataset=dataset)
            validate_capacity(cfg, root / 'cache', required_steps=2)
            with self.assertRaisesRegex(ValueError, 'reuse training data'):
                validate_capacity(cfg, root / 'cache', required_steps=10)


@unittest.skipUnless(os.environ.get('OSP_RUN_MODEL_TESTS') == '1', 'model execution requires opt-in')
class ShardedRun(unittest.TestCase):
    def test_supervised_sharded_lm_passes_verified_manifest_to_workers(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ('train0', 'train1', 'monitor', 'holdout'):
                (root / (name + '.txt')).write_text((name + ' abcdefghijklmnopqrstuvwxyz\n') * 100)
            dataset = {'source': 'local', 'format': 'text', 'cache_layout': 'sharded', 'splits': {
                'train': {'files': [str(root / 'train0.txt'), str(root / 'train1.txt')]},
                'monitor': {'files': [str(root / 'monitor.txt')]},
                'holdout': {'files': [str(root / 'holdout.txt')]}}}
            prepare(root / 'cache', dataset, min_free_bytes=0)
            spec = {'model': {'kind': 'lm', 'n_layer': 3, 'n_embd': 12, 'n_head': 3, 'block_size': 17},
                'experiment': {'arm': 'C2', 'workers': 2}, 'training': {'batch_size': 2, 'microbatch_size': 1},
                'execution': {'devices': ['cpu', 'cpu'], 'transport': 'socket', 'evaluation_segments': 2, 'evaluation_batch_size': 1},
                'dataset': dataset, 'data_root': str(root / 'cache'),
                'run': {'steps': 2, 'seconds': 60, 'rss_bytes': 8 * 2**30, 'allow_data_reuse': False}}
            result = launch(spec, root / 'run')
            self.assertEqual(result['status'], 'complete')
            report = json.loads((root / 'run/report.json').read_text())
            self.assertGreaterEqual(report['data_verification_seconds'], 0)
            self.assertEqual([item['split'] for item in report['evaluations']], ['monitor', 'monitor'])
            proof = json.loads((root / 'run/data-verification.json').read_text())
            self.assertEqual(proof['receipt']['manifest']['hash'], report['config']['data_hash'])

"""Comparison-generation checks and an opt-in tiny supervised data-path test."""
from hashlib import sha256
from itertools import combinations
import json
from math import prod
import os
from pathlib import Path
import tempfile
import unittest

from osp_gpu.balanced import balanced_block_holders
from osp_gpu.comparison import specifications, generate, subnetwork_assignment
from osp_gpu.config import configuration
from osp_gpu.corpus import prepare
from osp_gpu.data import validate_capacity
from osp_gpu.run import launch, resolve


class Comparison(unittest.TestCase):
    def assert_matched_arms(self, specs):
        self.assertEqual(set(specs), {'R', 'D50', 'O', 'C50'})
        plans = {arm: resolve(spec)[1] for arm, spec in specs.items()}
        for arm, plan in plans.items():
            with self.subTest(arm=arm):
                self.assertEqual(plan['arm'], arm)
                self.assertEqual(plan['num_workers'], 2)
                self.assertEqual(plan['batch_size'], 512)
                self.assertEqual(plan['microbatch_size'], 8)
                self.assertEqual(plan['devices'], ['cuda:0', 'cuda:1'])
                self.assertEqual(plan['transport'], 'nccl')
                self.assertEqual(plan['gradient_backend'], 'ddp' if arm == 'R' else 'manual')
                self.assertTrue(specs[arm]['execution']['concurrent'])
                self.assertEqual(specs[arm]['data_root'], specs['R']['data_root'])
                for field in ('model', 'dataset', 'seed', 'lr', 'lr_schedule', 'optimizer', 'grad_clip_norm',
                              'batch_size', 'microbatch_size', 'shuffle_block_segments', 'precision',
                              'attention_backend', 'evaluation_segments', 'evaluation_batch_size', 'evaluation_device'):
                    self.assertEqual(plan[field], plans['R'][field], field)
                diloco = arm in ('D50', 'C50')
                self.assertEqual(plan['H'], 50 if diloco else 1)
                self.assertEqual(plan['local_updates'], diloco)
                self.assertEqual(plan['outer_momentum'], diloco)
                self.assertEqual(plan['outer_optimizer'], {'type': 'nesterov', 'lr': .7, 'momentum': .9}
                                 if diloco else None)
                if arm in ('R', 'D50'):
                    self.assertEqual(plan['P_i'], [plan['P']] * 2)
                else:
                    self.assertLess(plan['P_i'][0], plan['P'])
                    self.assertEqual(plan['P_i'][0], plan['P_i'][1])
                    self.assertEqual(plan['holders'], plans['C50']['holders'])
                    if plan['model']['n_layer'] == 3:
                        self.assertEqual(plan['block_holders'], [[0, 1], [0], [1]])

    def test_preliminary_pairs_share_the_same_data_and_update_limits(self):
        root = Path(__file__).resolve().parents[1] / 'configs'
        specs = {arm: json.loads((root / f'preliminary_{arm.lower()}_c4.json').read_text())
                 for arm in ('R', 'D50', 'O', 'C50')}
        self.assert_matched_arms(specs)
        self.assertEqual(specs['O']['run'], specs['R']['run'])
        self.assertEqual(specs['D50']['run'], specs['C50']['run'])

    def test_shipped_screening_bundle_matches_generator_and_hashes(self):
        root = Path(__file__).resolve().parents[1] / 'configs/screening_c4'
        manifest = json.loads((root / 'comparison.json').read_text())
        self.assertEqual(set(manifest['files']), {'r.json', 'd50.json', 'o.json', 'c50.json'})
        specs = {}
        for name, expected in manifest['files'].items():
            payload = (root / name).read_bytes()
            self.assertEqual(sha256(payload).hexdigest(), expected, name)
            specs[Path(name).stem.upper()] = json.loads(payload)
        self.assert_matched_arms(specs)
        self.assertEqual(specs, specifications('screening', 400, 3600, '/workspace/osp-data/c4-screening'))
        self.assertEqual(manifest['global_target_tokens_per_arm'], 419430400)
        for spec in specs.values():
            self.assertEqual(spec['run'], specs['R']['run'])

    def test_full_c4_matrix_is_common_and_has_separate_validation_shards(self):
        specs = specifications('full', 88000, 900000, '/workspace/proposed-full-c4')
        self.assert_matched_arms(specs)
        first = specs['R']
        for spec in specs.values():
            self.assertEqual(spec['run'], first['run'])
            self.assertEqual(spec['training']['lr_schedule']['warmup_steps'], 1000)
            self.assertFalse(spec['run']['allow_data_reuse'])
        splits = first['dataset']['splits']
        self.assertEqual(splits['train']['files'], [f'en/c4-train.{i:05d}-of-01024.json.gz' for i in range(1024)])
        self.assertIsNone(splits['train']['max_bytes'])
        self.assertIsNone(splits['train']['max_documents'])
        self.assertEqual(splits['train']['offset'], 0)
        self.assertEqual(len({p for name in ('monitor', 'tune', 'holdout') for p in splits[name]['files']}), 3)

    def test_larger_architecture_counts_and_balanced_fixed_assignment(self):
        for scale, full, local in [('150M', 151181184, 89927040), ('400M', 388929024, 219041280)]:
            specs = specifications('screening', 400, 3600, '/workspace/proposed-data', model_scale=scale)
            self.assert_matched_arms(specs)
            self.assertEqual(specs['R']['model']['n_layer'], 12)
            self.assertEqual(specs['R']['model']['position_encoding'], 'rope')
            self.assertEqual(specs['R']['model']['norm'], 'rmsnorm')
            self.assertEqual(specs['R']['model']['activation'], 'swiglu')
            self.assertFalse(specs['R']['model']['linear_bias'])
            self.assertEqual(specs['R']['model']['residual_init'], 'global_depth')
            four = specifications('screening', 400, 3600, '/no/data', model_scale=scale, workers=4)
            self.assertEqual(resolve(four['D50'])[1]['P'], full)
            self.assertEqual(resolve(four['C50'])[1]['P_i'], [local] * 4)
            holders = specs['C50']['experiment']['assignment']['block_holders']
            self.assertEqual([sum(rank in h for h in holders) for rank in (0, 1)], [6, 6])
            self.assertTrue(all(len(h) == 1 for h in holders))

    def test_four_gpu_comparison_has_identical_uniform_masks_and_costs(self):
        for replicas in (1, 2, 3, 4):
            with self.subTest(replicas=replicas):
                specs = specifications('screening', 400, 3600, '/no/data', model_scale='150M',
                                       workers=4, coverage=replicas / 4)
                plans = {arm: resolve(spec)[1] for arm, spec in specs.items()}
                for arm, plan in plans.items():
                    self.assertEqual(plan['devices'], [f'cuda:{i}' for i in range(4)])
                    if arm in ('R', 'D50'):
                        self.assertEqual(plan['block_holders'], [list(range(4))] * 12)
                        continue
                    self.assertEqual(plan['coverage'], replicas / 4)
                    self.assertEqual(plan['holders'], plans['O']['holders'])
                    self.assertEqual(plan['holders']['embedding.weight'], list(range(4)))
                    groups = plan['block_holders']
                    self.assertEqual([len(set(g)) for g in groups], [replicas] * 12)
                    self.assertEqual([sum(r in g for g in groups) for r in range(4)], [3 * replicas] * 4)
                    for a, b in combinations(range(4), 2):
                        self.assertEqual(sum(a in g and b in g for g in groups), replicas * (replicas - 1))
                    self.assertEqual(len(set(plan['P_i'])), 1)
                    volumes = [sum(4 * prod(plan['shapes'][name]) for name, owners in plan['holders'].items()
                                   if len(owners) > 1 and rank in owners) for rank in range(4)]
                    self.assertEqual(len(set(volumes)), 1)
                    self.assertEqual(plan['nccl_training_operand_bytes_per_round'],
                                     sum(volumes) + (32 if arm == 'O' else 0))
                    self.assertEqual(plan['nccl_monitor_operand_bytes_per_evaluation'], 0)
                    spec = specs[arm]
                    parallel = resolve({**spec, 'execution': {**spec['execution'], 'parallel_monitor': True}})[1]
                    missing = sum(4 * prod(plan['shapes'][name]) for name, owners in plan['holders'].items()
                                  if 0 not in owners)
                    self.assertEqual(parallel['nccl_monitor_payload_bytes_per_evaluation'], missing)
                    self.assertEqual(parallel['nccl_monitor_operand_bytes_per_evaluation'],
                                     2 * missing)
                    if replicas == 2:
                        self.assertEqual(volumes, [359708160] * 4)
                        self.assertEqual(plan['P_i'], [89927040] * 4)
                        self.assertFalse(set(groups[0]) & set(groups[-1]))
                        self.assertTrue(all(len(set(a) & set(b)) == 1 for a, b in zip(groups, groups[1:])))

    def test_saved_assignment_is_independent_of_interval_seed_and_stage(self):
        reference = specifications('screening', 400, 3600, '/no/data', model_scale='150M', workers=4)
        assignment = reference['O']['experiment']['assignment']
        self.assertEqual(assignment, reference['C50']['experiment']['assignment'])
        with tempfile.TemporaryDirectory() as folder:
            root = generate(folder, stage='full', steps=1000, seconds=3600, data_root='/no/data',
                            workers=4, model_scale='150M', coverage=.5, seed=11, sync_interval=100)
            manifest = json.loads((root / 'comparison.json').read_text())
            self.assertEqual(set(manifest['files']), {'r.json', 'd100.json', 'o.json', 'c100.json'})
            self.assertEqual(manifest['block_holders'], assignment['block_holders'])
            self.assertEqual(manifest['global_target_tokens_per_arm'], 4 * 512 * 1024 * 1000)
            for name in ('o.json', 'c100.json'):
                spec = json.loads((root / name).read_text())
                self.assertEqual(spec['experiment']['assignment'], assignment)
                self.assertEqual(resolve(spec)[1]['H'], 1 if name == 'o.json' else 100)

    def test_incomplete_combinations_balance_work_and_pair_overlap(self):
        for layers, workers in ((16, 4), (24, 8), (32, 8)):
            with self.subTest(layers=layers, workers=workers):
                groups = balanced_block_holders(layers, workers, workers // 2)
                self.assertEqual(groups, balanced_block_holders(layers, workers, workers // 2))
                self.assertEqual([len(set(g)) for g in groups], [workers // 2] * layers)
                self.assertEqual([sum(i in g for g in groups) for i in range(workers)], [layers // 2] * workers)
                counts = [sum(i in g and j in g for g in groups) for i, j in combinations(range(workers), 2)]
                self.assertEqual(max(counts) - min(counts), 1)

    def test_impossible_layouts_fail_before_writing(self):
        for coverage in (True, 0, .4, 1.1, float('nan')):
            with self.assertRaises(ValueError):
                subnetwork_assignment(12, 4, coverage)
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, 'equal workload'):
                generate(folder, stage='screening', steps=400, seconds=3600, data_root='/no/data',
                         model_scale='60M', workers=2, coverage=.5)
            self.assertFalse(list(Path(folder).iterdir()))
        with self.assertRaisesRegex(ValueError, 'sync_interval'):
            specifications('screening', 400, 3600, '/no/data', sync_interval=0)

    def test_generation_is_metadata_only_and_does_not_overwrite_freeze(self):
        with tempfile.TemporaryDirectory() as folder:
            root = generate(folder, stage='screening', steps=400, seconds=3600,
                            data_root='/workspace/not-downloaded')
            manifest = json.loads((root / 'comparison.json').read_text())
            self.assertEqual(set(manifest['files']), {'r.json', 'd50.json', 'o.json', 'c50.json'})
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
            cfg = report['config']
            payload = report['communication']['payload_by_category']
            self.assertEqual(payload['training_tensor'], cfg['socket_training_payload_bytes_per_round'])
            self.assertEqual(payload['snapshot_evaluation'], 2 * 4 * cfg['P'])
            self.assertEqual(report['communication']['nccl_training_operand_bytes'], 0)
            proof = json.loads((root / 'run/data-verification.json').read_text())
            self.assertEqual(proof['receipt']['manifest']['hash'], report['config']['data_hash'])

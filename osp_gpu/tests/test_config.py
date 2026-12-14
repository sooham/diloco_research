"""Configuration and ledger tests: no model construction or GPU execution."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from osp_gpu.config import configuration, experiment
from osp_gpu.guard import locked, reserve, finish
from osp_gpu.ownership import cyclic_holders, assignment_for
from osp_gpu.run import resolve
from osp_gpu.utils import write


def specification():
    return {'model': {'kind': 'residual'}, 'experiment': {'arm': 'C3'}, 'training': {},
            'execution': {'devices': ['cpu'] * 4, 'transport': 'socket'},
            'run': {'steps': 6, 'evaluation_interval': 3, 'seconds': 30, 'rss_bytes': 2**30}}


class Config(unittest.TestCase):
    def test_language_model_microbatches_across_methods(self):
        for arm in ('R', 'O', 'D50', 'C50', 'A50'):
            with self.subTest(arm=arm):
                cfg = configuration('lm', arm, batch_size=512)
                self.assertEqual((cfg['batch_size'], cfg['microbatch_size']), (512, 8))
                self.assertEqual(configuration('lm', arm, batch_size=3)['microbatch_size'], 3)
                self.assertEqual(configuration('lm', arm, batch_size=512, microbatch_size=2)['microbatch_size'], 2)
        self.assertEqual(configuration('residual', batch_size=16)['microbatch_size'], 16)

    def test_every_family_and_general_intervals(self):
        for arm, interval, local, momentum in [('R', 1, False, False), ('O', 1, False, False),
                ('D7', 7, True, True), ('C123', 123, True, True), ('A11', 11, True, False)]:
            with self.subTest(arm=arm):
                policy = experiment(arm)
                self.assertEqual((policy['H'], policy['local_updates'], policy['outer_momentum']), (interval, local, momentum))
        for bad in ('C0', 'D-1', 'A1.5', 'R1', 'O8', 'C01', 'c8', '', None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                experiment(bad)
        with self.assertRaises(ValueError):
            experiment('D8', .5)
        self.assertEqual(experiment('C8', 1)['coverage'], 1)

    def test_fixed_counts_and_positive_coverage(self):
        legacy = dict(norm='layernorm', position_encoding='learned', activation='gelu',
                      linear_bias=True, residual_init='standard')
        for options, tiny, small, payload in [
                ({}, (1220224, 824448), (19405312, 12980736), 16620544),
                (legacy, (1239040, 842496), (19111936, 12807168), 17047552)]:
            for size, (full, owned) in [('tiny', tiny), ('small', small)]:
                plan = configuration('lm', 'C32', model_size=size, model=options)
                self.assertEqual(plan['P'], full)
                self.assertEqual(plan['P_i'], [owned] * 4)
                if size == 'tiny':
                    self.assertEqual(plan['socket_training_payload_bytes_per_round'], payload)
        for coverage in (.5, .75, 1):
            self.assertTrue(all(cyclic_holders(block, coverage) for block in range(6)))

    def test_lm_architecture_defaults_and_independent_choices(self):
        original = dict(specification(), model={'kind': 'lm'}, data_root='/no/data')
        spec, plan, _ = resolve(original)
        for key, value in [('activation', 'swiglu'), ('norm', 'rmsnorm'),
                           ('linear_bias', False), ('residual_init', 'global_depth'),
                           ('position_encoding', 'rope'), ('rope_theta', 10000.)]:
            self.assertNotIn(key, original['model'])
            self.assertEqual(spec['model'][key], value)
            self.assertEqual(plan['model'][key], value)
        self.assertEqual(resolve(spec)[1], plan)
        for norm in ('rmsnorm', 'layernorm'):
            for position in ('rope', 'learned'):
                options = dict(norm=norm, position_encoding=position, rope_theta=5000)
                cfg = configuration('lm', 'C2', model=options)
                self.assertEqual('position.weight' in cfg['holders'], position == 'learned')
                for name in ('norm', 'blocks.0.norm1', 'blocks.0.norm2'):
                    self.assertIn(name + '.weight', cfg['shapes'])
                    self.assertEqual(name + '.bias' in cfg['shapes'], norm == 'layernorm')
                self.assertNotIn('blocks.0.proj.bias', cfg['shapes'])
                self.assertEqual(cfg['model']['rope_theta'], 5000)

    def test_invalid_lm_architecture_choices(self):
        for model in [dict(linear_bias=1), dict(residual_init='local'),
                      dict(activation='relu'), dict(norm='batchnorm'), dict(position_encoding='absolute'),
                      dict(head_dim=7), dict(n_embd=28, n_head=4),
                      *(dict(rope_theta=x) for x in (0, -2, True, '10', float('nan'), float('inf')))]:
            with self.subTest(model=model), self.assertRaises(ValueError):
                configuration('lm', model=model)
        configuration('lm', model=dict(position_encoding='learned', head_dim=7))

    def test_devices_data_shape_and_round_boundaries(self):
        for devices in (['cuda:0'] * 4, ['cpu'] * 4, ['cuda:0', 'cuda:1']):
            with self.assertRaises(ValueError):
                configuration(devices=devices, transport='nccl')
        self.assertEqual(configuration('lm', model={'block_size': 32})['model']['block_size'], 32)
        spec = specification()
        original = copy.deepcopy(spec)
        resolved, plan, _ = resolve(spec)
        self.assertEqual(spec, original)
        self.assertEqual(resolved['run']['checkpoint_interval'], 3)
        spec['run']['steps'] = 7
        with self.assertRaises(ValueError):
            resolve(spec)

    def test_ledger_no_retry_and_remaining_budget_on_clean_pause(self):
        spec, _, _ = resolve(specification())
        with tempfile.TemporaryDirectory() as folder, locked(folder):
            root = Path(folder)
            self.assertEqual(reserve(root, spec, 'binding'), (30, 1))
            write(root / 'report.json', {'status': 'paused'})
            finish(root, {'elapsed_seconds': 5}, 'paused')
            self.assertEqual(reserve(root, spec, 'binding', resume=True), (25, 2))
            finish(root, {'elapsed_seconds': 3}, 'failed')
            with self.assertRaises(ValueError):
                reserve(root, spec, 'binding', resume=True)
            self.assertEqual(json.loads((root / 'ledger.json').read_text())['seconds'], 8)

    def test_historical_ledger_and_changed_report_fail_closed(self):
        spec, _, _ = resolve(specification())
        with tempfile.TemporaryDirectory() as folder, locked(folder):
            root = Path(folder)
            write(root / 'ledger.json', {'format': 2})
            with self.assertRaises(ValueError):
                reserve(root, spec, 'binding', resume=True)
        with tempfile.TemporaryDirectory() as folder, locked(folder):
            root = Path(folder)
            reserve(root, spec, 'binding')
            write(root / 'report.json', {'status': 'paused'})
            finish(root, {'elapsed_seconds': 5}, 'paused')
            write(root / 'report.json', {'status': 'changed'})
            with self.assertRaises(ValueError):
                reserve(root, spec, 'binding', resume=True)

    def test_variable_models_workers_and_assignment(self):
        for workers in (1, 2, 3, 5):
            for layers in (1, 3, 8):
                with self.subTest(workers=workers, layers=layers):
                    plan = configuration('lm', 'C7', workers=workers,
                        model={'n_layer': layers, 'n_embd': 48, 'n_head': 3, 'block_size': 257},
                        assignment={'strategy': 'cyclic', 'replicas': 1, 'shared_blocks': [0]})
                    self.assertEqual(plan['workers'], [f'worker-{i}' for i in range(workers)])
                    self.assertNotIn('position.weight', plan['shapes'])
                    self.assertEqual(plan['model']['block_size'], 257)
                    self.assertEqual(len(plan['P_i']), workers)
                    self.assertEqual(len(plan['block_holders']), layers)
                    self.assertEqual(plan['block_holders'][0], list(range(workers)))
                    self.assertTrue(all(len(ranks) == 1 for ranks in plan['block_holders'][1:]))
        holders = [[2, 0], [1], [2, 1]]
        plan = configuration('residual', 'A2', workers=3,
            model={'n_layer': 3, 'n_embd': 17, 'input_dim': 7, 'output_dim': 5},
            assignment={'strategy': 'explicit', 'block_holders': holders})
        self.assertEqual(plan['block_holders'], [[0, 2], [1], [1, 2]])
        self.assertEqual(plan['holders']['blocks.1.fc1.weight'], [1])
        self.assertEqual(plan['holders']['stem.weight'], [0, 1, 2])
        self.assertEqual(holders[0], [2, 0])  # caller dictionary was not mutated

    def test_invalid_layouts_fail_before_launch(self):
        bad = [dict(workers=0), dict(workers=True), dict(workers=3, devices=['cpu'] * 4),
               dict(model={'n_layer': 0}), dict(model={'n_embd': 17, 'n_head': 3}),
               dict(assignment={'strategy': 'explicit', 'block_holders': [[0]]}),
               dict(workers=2, assignment={'strategy': 'cyclic', 'replicas': 3}),
               dict(assignment={'strategy': 'cyclic', 'shared_blocks': [6]}),
               dict(assignment={'strategy': 'cyclic', 'shared_blocks': [0, 0]}),
               dict(coverage=.5, assignment={'strategy': 'full'}),
               dict(batch_size=0), dict(evaluation_batch_size=True), dict(shuffle_block_segments=0)]
        for options in bad:
            with self.subTest(options=options), self.assertRaises(ValueError):
                configuration('lm', 'C3', **options)
        for holders in ([[0], []], [[0], [0, 0]], [[0], [2]], [[0], [True]]):
            with self.assertRaises(ValueError):
                assignment_for(2, 2, assignment={'strategy': 'explicit', 'block_holders': holders})
        for arm in ('R', 'D3'):
            with self.assertRaises(ValueError):
                configuration('lm', arm, assignment={'strategy': 'cyclic', 'replicas': 1})
        self.assertEqual(configuration('lm', 'R', workers=1)['socket_training_payload_bytes_per_round'], 0)
        self.assertEqual(configuration('lm', workers=2, devices=['cuda:0', 'cuda:1'], transport='nccl')['num_workers'], 2)

    def test_context_worker_and_batch_aware_accounting(self):
        from osp_gpu.metrics import training_flops_per_step, evaluation_flops
        one = configuration('lm', 'R', workers=1, batch_size=1, model={'n_layer': 2, 'block_size': 17})
        three = configuration('lm', 'R', workers=3, batch_size=1, model={'n_layer': 2, 'block_size': 17})
        self.assertGreater(training_flops_per_step(three), training_flops_per_step(one))
        deep = configuration('lm', 'R', workers=1, model={'n_layer': 4, 'block_size': 17})
        self.assertGreater(evaluation_flops(deep, 100), evaluation_flops(one, 100))
        self.assertEqual(evaluation_flops(one, 200), 2 * evaluation_flops(one, 100))

    def test_swiglu_flops_include_both_halves_of_packed_projection(self):
        from osp_gpu.metrics import training_flops_per_step, evaluation_flops
        for activation in ('swiglu', 'gelu'):
            cfg = configuration('lm', 'R', workers=1, batch_size=1,
                                model=dict(n_layer=1, n_embd=896, n_head=16, head_dim=64,
                                           block_size=17, activation=activation))
            projections = sum(s[0] * s[1] for name, s in cfg['shapes'].items()
                              if name.startswith('blocks.') and len(s) == 2)
            forward = 17 * (2 * projections + 4 * 17 * 1024 + 2 * 896 * 256)
            self.assertEqual(evaluation_flops(cfg, 17), forward)
            self.assertEqual(training_flops_per_step(cfg), 3 * forward + 21 * cfg['P'])

    def test_shipped_examples_resolve_without_data_or_models(self):
        root = Path(__file__).resolve().parents[1]
        for path in [root / 'example.json', *sorted((root / 'configs').glob('*.json'))]:
            with self.subTest(path=path.name):
                spec, plan, _ = resolve(json.loads(path.read_text()))
                self.assertEqual(len(plan['devices']), plan['num_workers'])
                self.assertEqual(len(plan['block_holders']), plan['model']['n_layer'])
                self.assertEqual(spec['dataset'], plan['dataset'])

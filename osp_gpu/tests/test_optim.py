"""Optimizer configuration/math tests: no models, forward passes, or GPU use."""
import copy
import json
import math
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch
from osp_gpu.config import configuration
from osp_gpu.optim import (optimizer, optimizer_config, lr_schedule_config,
                           outer_optimizer_config, schedule, clipping_info, validate_optimizer)
from osp_gpu.run import resolve
from osp_gpu.tests.test_config import specification


class Optimization(unittest.TestCase):
    def test_default_schedule_exactly_preserves_previous_arithmetic(self):
        def previous(peak, step, compute):
            completed = step + 1
            if compute is not None:
                completed = min(2048, completed * compute['per_step'] * 2048 / compute['budget'])
            completed = min(completed, 2048)
            if completed <= 128:
                return peak * completed / 128
            return peak * (.1 + .9 * .5 * (1 + math.cos(math.pi * (completed - 128) / 1920)))
        for compute in (None, {'budget': 601, 'per_step': 7}):
            for step in [*range(4096), 100000]:
                self.assertEqual(schedule(.001, step, compute), previous(.001, step, compute))

    def test_custom_schedule_boundaries_and_floor(self):
        for kind in ('cosine', 'linear'):
            settings = {'type': kind, 'warmup_steps': 2, 'decay_steps': 6, 'min_lr_ratio': .2}
            self.assertEqual(schedule(.01, 0, config=settings), .005)
            self.assertEqual(schedule(.01, 1, config=settings), .01)
            self.assertAlmostEqual(schedule(.01, 3, config=settings), .006)
            self.assertAlmostEqual(schedule(.01, 5, config=settings), .002)
            self.assertEqual(schedule(.01, 5, config=settings), schedule(.01, 1000, config=settings))
        settings['type'] = 'constant'
        self.assertEqual(schedule(.01, 0, config=settings), .005)
        for step in (1, 3, 5, 1000):
            self.assertEqual(schedule(.01, step, config=settings), .01)
        self.assertEqual(schedule(.01, 0, config={'type': 'constant', 'warmup_steps': 0}), .01)
        self.assertEqual(schedule(.01, 100, config={'warmup_steps': 0, 'decay_steps': 10, 'min_lr_ratio': 0}), 0)

    def test_compute_progress_uses_configured_schedule_duration(self):
        options = {'type': 'linear', 'warmup_steps': 2, 'decay_steps': 10, 'min_lr_ratio': .2}
        compute = {'budget': 100, 'per_step': 5}
        self.assertEqual(schedule(.01, 0, compute, options), .0025)
        self.assertEqual(schedule(.01, 3, compute, options), .01)
        self.assertAlmostEqual(schedule(.01, 19, compute, options), .002)
        self.assertEqual(schedule(.01, 19, compute, options), schedule(.01, 10000, compute, options))

    def test_invalid_hyperparameters_are_rejected(self):
        bad = [
            {'optimizer': []}, {'optimizer': {'type': 'sgd'}}, {'optimizer': {'betas': [.9]}},
            {'optimizer': {'betas': [1, .9]}}, {'optimizer': {'betas': [.9, float('nan')]}},
            {'optimizer': {'eps': 0}}, {'optimizer': {'weight_decay': -1}},
            {'optimizer': {'vector_weight_decay': True}}, {'optimizer': {'foreach': True}},
            {'lr_schedule': {'type': 'unknown'}}, {'lr_schedule': {'warmup_steps': -1}},
            {'lr_schedule': {'warmup_steps': True}}, {'lr_schedule': {'decay_steps': 128}},
            {'lr_schedule': {'min_lr_ratio': 1.1}}, {'lr_schedule': {'min_lr_ratio': float('inf')}},
            {'lr_schedule': {'warmup': 10}}, {'grad_clip_norm': 0}, {'grad_clip_norm': float('nan')},
            {'outer_optimizer': {'momentum': 1}}, {'outer_optimizer': {'lr': -1}},
            {'outer_optimizer': {'type': 'adamw'}}]
        for options in bad:
            with self.subTest(options=options), self.assertRaises(ValueError):
                configuration('residual', 'C3', **options)

    def test_adamw_factory_passes_settings_to_parameter_groups(self):
        matrix, vector = SimpleNamespace(ndim=2), SimpleNamespace(ndim=1)
        parameters = SimpleNamespace(named_parameters=lambda: [('matrix', matrix), ('vector', vector)])
        options = {'type': 'adamw', 'betas': [.8, .97], 'eps': 1e-6,
                   'weight_decay': .2, 'vector_weight_decay': .03}
        original = copy.deepcopy(options)
        with patch('osp_gpu.optim.torch.optim.AdamW') as factory:
            optimizer(parameters, .004, options)
        groups = factory.call_args.args[0]
        self.assertEqual(groups, [{'params': [matrix], 'weight_decay': .2}, {'params': [vector], 'weight_decay': .03}])
        self.assertEqual(factory.call_args.kwargs, {'lr': .004, 'betas': (.8, .97), 'eps': 1e-6, 'foreach': False, 'fused': False})
        self.assertEqual(options, original)

    def test_outer_settings_preserve_family_semantics(self):
        cfg = configuration('residual', 'D7', outer_optimizer={'lr': .4, 'momentum': .8})
        self.assertEqual((cfg['eta'], cfg['mu']), (.4, .8))
        self.assertTrue(cfg['outer_momentum'])
        for family in ('R', 'O'):
            self.assertIsNone(outer_optimizer_config(None, family))
            with self.assertRaises(ValueError):
                outer_optimizer_config({'lr': .4}, family)
        self.assertEqual(outer_optimizer_config(None, 'A'), {'type': 'average', 'lr': 1.0, 'momentum': 0.0})
        with self.assertRaises(ValueError):
            outer_optimizer_config({'lr': .5}, 'A')

    def test_clipping_threshold_and_disable(self):
        self.assertEqual(clipping_info(4, .5), {'norm': 4, 'factor': .5 / (4 + 1e-6)})
        self.assertEqual(clipping_info(.1, 2)['factor'], 1)
        self.assertEqual(clipping_info(100, None)['factor'], 1)
        self.assertIsNone(configuration(grad_clip_norm=None)['grad_clip_norm'])
        for norm in (-1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                clipping_info(norm, None)

    def test_resume_validation_uses_configured_schedule(self):
        cfg = configuration(lr=.01, lr_schedule={'warmup_steps': 2, 'decay_steps': 6, 'min_lr_ratio': .2})
        parameter = torch.zeros(2, 3)
        groups = [{'params': [0], 'lr': .01, 'betas': (.9, .95)}]
        worker = SimpleNamespace(cfg=cfg, expected_groups=groups,
                                 opt=SimpleNamespace(param_groups=[{'params': [parameter]}]))
        saved = {'param_groups': copy.deepcopy(groups), 'state': {0: {
            'step': torch.tensor(3.), 'exp_avg': torch.zeros_like(parameter), 'exp_avg_sq': torch.ones_like(parameter)}}}
        saved['param_groups'][0]['lr'] = schedule(.01, 2, config=cfg['lr_schedule'])
        validate_optimizer(worker, saved, 3)
        saved['param_groups'][0]['lr'] = .01
        with self.assertRaises(ValueError):
            validate_optimizer(worker, saved, 3)

    def test_training_options_round_trip_without_mutating_input(self):
        spec = specification()
        spec['training'] = {'lr': .004, 'optimizer': {'betas': [.8, .97], 'weight_decay': .2},
            'lr_schedule': {'type': 'linear', 'warmup_steps': 0, 'decay_steps': 12, 'min_lr_ratio': .25},
            'outer_optimizer': {'lr': .4, 'momentum': .8}, 'grad_clip_norm': None}
        original = copy.deepcopy(spec)
        resolved, plan, args = resolve(spec)
        self.assertEqual(spec, original)
        for key in ('optimizer', 'lr_schedule', 'outer_optimizer', 'grad_clip_norm'):
            self.assertEqual(resolved['training'][key], plan[key])
        self.assertEqual(configuration(**args), plan)
        self.assertEqual(resolve(resolved)[1], plan)

    def test_every_shipped_configuration_exposes_training_options(self):
        root = Path(__file__).resolve().parents[1]
        paths = [root / 'example.json', *sorted((root / 'configs').glob('*.json')), root / 'diloco.json']
        for path in paths:
            with self.subTest(path=path.name):
                value = json.loads(path.read_text())
                training = value['common']['training'] if path.name == 'diloco.json' else value['training']
                for key in ('lr', 'optimizer', 'lr_schedule', 'grad_clip_norm', 'outer_optimizer'):
                    self.assertIn(key, training)
                self.assertEqual(training['optimizer'], optimizer_config(training['optimizer']))
                self.assertEqual(training['lr_schedule'], lr_schedule_config(training['lr_schedule']))
                if path.name != 'diloco.json':
                    _, plan, _ = resolve(value)
                    self.assertEqual(plan['optimizer'], training['optimizer'])
                else:
                    self.assertFalse(value['runtime_status']['launch_ready'])
                    self.assertEqual(training['batch_size'], 512)

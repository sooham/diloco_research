"""The performance controls must not change the experiment being timed."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from osp_gpu.comparison import specifications
from osp_gpu.run import resolve
from osp_gpu.scripts import ddp, methods
from osp_gpu.scripts.profile_four import local_metrics, plan
from osp_gpu.scripts.profile_kernels import summarize_cuda_events


class FourGPUProfile(unittest.TestCase):
    def test_ddp_and_combined_presets_reproduce_profiled_settings(self):
        for scale, mb in (('150M', 8), ('400M', 16)):
            original = plan('/no/data', scale, 'R', 'stock')
            spec, _ = ddp.tuned_spec(original, preset=True, rtx5090=True)
            self.assertEqual(spec, plan('/no/data', scale, 'R', 'compiled', mb))
            self.assertEqual(ddp.tuned_spec(original, preset=True)[0], original)
            self.assertEqual(original['training']['microbatch_size'], 8)
            self.assertNotIn('fused_ce', original['execution'])
            original['model']['activation'] = 'gelu'
            self.assertEqual(ddp.tuned_spec(original, preset=True, rtx5090=True)[0], original)
            combined = plan('/no/data', scale, 'C50', 'stock', warm_local=True)
            self.assertEqual(methods.tuned_spec(combined)[0],
                             plan('/no/data', scale, 'C50', 'compiled', warm_local=True))
            matched = specifications('screening', 400, 3600, '/no/data', workers=4, model_scale=scale)
            for arm, settings in [('R', dict(preset=True, rtx5090=True)), ('C50', {})]:
                tune = ddp.tuned_spec if arm == 'R' else methods.tuned_spec
                fast, cfg = tune(matched[arm], **settings)
                self.assertEqual(fast['experiment'], matched[arm]['experiment'])
                self.assertEqual(fast['model'], matched[arm]['model'])
                self.assertEqual(fast['run'], matched[arm]['run'])
                self.assertEqual(cfg['batch_size'], 512)
                self.assertEqual(cfg['microbatch_size'], mb if arm == 'R' else 8)
                self.assertEqual(cfg['evaluation_segments'], 1024)
                self.assertEqual(cfg['evaluation_batch_size'], 4)
                override = tune(matched[arm], microbatch=4, evaluation_batch=2, **settings)[1]
                self.assertEqual((override['microbatch_size'], override['evaluation_batch_size']), (4, 2))
            combined['experiment']['assignment'] = {'strategy': 'full'}
            with self.assertRaises(ValueError):
                methods.tuned_spec(combined)

    def test_card_count_must_match_workers(self):
        card = 'NVIDIA GeForce RTX 5090\n'
        with patch('subprocess.check_output', return_value=card * 4):
            self.assertTrue(ddp.has_5090s(4))
            self.assertFalse(ddp.has_5090_pair())
        with patch('subprocess.check_output', return_value=card * 2):
            self.assertFalse(ddp.has_5090s(4))

    def test_warm_local_uses_same_token_budget_and_assignment(self):
        for scale in ('150M', '400M'):
            for arm in ('C50', 'D50'):
                short = plan('/no/data', scale, arm, 'stock')
                warm = plan('/no/data', scale, arm, 'stock', warm_local=True)
                compiled = plan('/no/data', scale, arm, 'compiled', warm_local=True)
                self.assertTrue(compiled['execution'].pop('compile_local'))
                self.assertEqual(warm, compiled)
                self.assertEqual(warm['experiment'], short['experiment'])
                self.assertEqual(warm['model'], short['model'])
                self.assertEqual(warm['training']['batch_size'], 16)
                self.assertEqual(warm['run']['steps'], 200)
                self.assertEqual(warm['training']['batch_size'] * warm['run']['steps'],
                                 short['training']['batch_size'] * short['run']['steps'])
        with self.assertRaisesRegex(ValueError, 'D50 or C50'):
            plan('/no/data', '150M', 'R', 'stock', warm_local=True)

    def test_local_metrics_exclude_only_cold_round(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            report = dict(steps=200, status='complete', training_targets=400,
                          training_round_wall_seconds=20, evaluations=[dict(step=0), dict(step=200, loss=8)])
            (path / 'report.json').write_text(json.dumps(report))
            rows = [json.dumps(dict(step=i * 50, round_wall_seconds=s))
                    for i, s in enumerate((14, 1, 2, 3), 1)]
            (path / 'rounds.jsonl').write_text('\n'.join(rows))
            metrics = local_metrics(path)
            self.assertEqual(metrics['training_targets_per_second_including_startup'], 20)
            self.assertEqual(metrics['training_targets_per_second'], 50)
            (path / 'rounds.jsonl').write_text('\n'.join(rows[:-1]))
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                local_metrics(path)

    def test_compiled_graph_ranges_do_not_double_count_cuda_time(self):
        def event(name, us, device=torch.autograd.DeviceType.CUDA, **kwargs):
            return SimpleNamespace(name=name, self_device_time_total=us, device_type=device, **kwargs)

        summary = summarize_cuda_events([
            event('## Call CompiledFxGraph example', 90),
            event('custom range', 70, is_user_annotation=True),
            event('aten::mm', 75, torch.autograd.DeviceType.CPU),
            event('gemm', 40), event('gemm', 30), event('normalize', 20),
        ])
        self.assertEqual(summary, dict(total_kernel_us=90, launches=3, top=[
            dict(name='gemm', count=2, us=70), dict(name='normalize', count=1, us=20)]))

    def test_compare_execution_only(self):
        catalog = json.loads((Path(__file__).resolve().parents[1] / 'diloco.json').read_text())
        for scale, count in [('150M', 151181184), ('400M', 388929024)]:
            architecture = {**catalog['common']['model'], **catalog['variants']['diloco_' + scale]['model']}
            for arm in ('R', 'O', 'D50', 'C50'):
                with self.subTest(scale=scale, arm=arm):
                    before = plan('/no/data', scale, arm, 'stock')
                    after = plan('/no/data', scale, arm, 'compiled')
                    self.assertEqual(before['model'], architecture)
                    self.assertEqual(set(before['dataset']['splits']), {'train', 'monitor'})
                    self.assertFalse(before['run']['allow_data_reuse'])
                    self.assertEqual(before['execution']['devices'], [f'cuda:{i}' for i in range(4)])
                    self.assertEqual(before['training']['batch_size'], 64 if arm.endswith('50') else 512)
                    self.assertEqual(before['run']['steps'], 50 if arm.endswith('50') else 8)
                    self.assertEqual(resolve(after)[1]['P'], count)
                    for key in (('compile_ddp', 'fused_ce') if arm == 'R' else ('compile_local',)):
                        self.assertTrue(after['execution'].pop(key))
                    self.assertEqual(before, after)

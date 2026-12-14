"""DDP-only launch controls. Model execution requires an explicit two-GPU opt-in."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from osp_gpu.evaluation import monitor_range
from osp_gpu.run import resolve
from osp_gpu.runtime import ProcessTraining
from osp_gpu.scripts.ddp import benchmark_metrics, has_5090_pair, tuned_spec
from osp_gpu.scripts.prepare_ddp_profile import plans


ROOT = Path(__file__).resolve().parents[2]
PLANS = ROOT / 'osp_gpu/configs/screening_c4'


class Controls(unittest.TestCase):
    def setUp(self):
        self.plan = json.loads((PLANS / 'r.json').read_text())

    def test_overrides_are_bound_without_touching_original(self):
        expected = copy.deepcopy(self.plan)
        spec, cfg = tuned_spec(self.plan, 16, 4, True)
        self.assertEqual(self.plan, expected)
        expected['training']['microbatch_size'] = 16
        expected['execution'].update(evaluation_batch_size=4, compile_ddp=True)
        self.assertEqual(spec, expected)
        self.assertEqual(cfg['batch_size'], 512)
        self.assertEqual(cfg['evaluation_segments'], 1024)
        self.assertTrue(cfg['compile_ddp'])
        self.assertNotIn('compile_ddp', resolve(self.plan)[1])
        self.assertTrue(resolve(spec)[2]['compile_ddp'])

    def test_rejects_other_arms_and_invalid_parameters(self):
        for filename in ('o.json', 'd50.json', 'c50.json'):
            other = json.loads((PLANS / filename).read_text())
            with self.assertRaisesRegex(ValueError, 'native DDP'):
                tuned_spec(other, 16, 8, True)
            other['execution']['compile_ddp'] = True
            with self.assertRaisesRegex(ValueError, 'compile_ddp'):
                resolve(other)
        for values in [(513, 4, True), (0, 8, True), (4, -1, False), (4, 4, 'False')]:
            with self.assertRaises(ValueError):
                tuned_spec(self.plan, *values)

    def test_fused_ddp_is_explicit_and_bound(self):
        spec, cfg = tuned_spec(self.plan, 32, 4, True, fused_ce=True)
        self.assertTrue(cfg['fused_ce'])
        self.assertTrue(resolve(spec)[2]['fused_ce'])
        self.assertNotIn('fused_ce', resolve(self.plan)[1])
        for filename in ('o.json', 'd50.json', 'c50.json'):
            other = json.loads((PLANS / filename).read_text())
            other['execution']['fused_ce'] = True
            with self.assertRaisesRegex(ValueError, 'fused_ce'):
                resolve(other)
        with self.assertRaisesRegex(ValueError, 'fused_ce'):
            tuned_spec(self.plan, fused_ce=1)
        spec['execution']['precision'] = 'float32'
        with self.assertRaisesRegex(ValueError, 'fused_ce'):
            resolve(spec)

    def test_benchmark_respects_caps_and_counts_all_training_targets(self):
        self.plan['run']['seconds'] = 125
        spec, _ = tuned_spec(self.plan, bench=True)
        self.assertEqual(spec['run']['seconds'], 125)
        self.assertEqual(spec['run']['max_sessions'], 1)
        self.assertEqual(spec['run']['steps'], 8)
        self.assertEqual(spec['training'], self.plan['training'])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            report = dict(status='complete', training_targets=800, resources={},
                          evaluations=[dict(step=0), dict(step=8, loss=8, evaluation_seconds=4, assembly_seconds=1)])
            (path / 'report.json').write_text(json.dumps(report))
            rows = [json.dumps(dict(step=i, round_wall_seconds=t))
                    for i, t in enumerate([25, 7, 2, 2, 2, 2, 2, 2], 1)]
            (path / 'rounds.jsonl').write_text('\n'.join(rows))
            (path / 'gpu.csv').write_text('time, 0, 98, 70, 7218, 169, 56, 2800\n'
                                         'time, 1, 98, 70, 7022, 169, 56, 2800\n'
                                         'time, 0, 0, 0, 1, 4, 36, 2400\n')
            result = benchmark_metrics(path)
            self.assertEqual(result['sampled_peak_mib_by_physical_gpu'], {'0': 7218, '1': 7022})
            self.assertEqual(result['training_targets_per_second'], 50)
            self.assertEqual(result['median_step_seconds'], 2)
            self.assertEqual(result['first_step_seconds'], 25)
            (path / 'rounds.jsonl').write_text('\n'.join(rows[:-1]))
            with self.assertRaises(ValueError):
                benchmark_metrics(path)

    def test_make_targets_keep_matched_launches_isolated(self):
        def make(*args):
            return subprocess.check_output(['make', '-n', *args], cwd=ROOT, text=True)
        overrides = ('DDP_MICROBATCH=12', 'DDP_EVAL_BATCH=4', 'DDP_COMPILE=1', 'DDP_FUSED_CE=0',
                     'DDP_HARDWARE=5090', 'DDP_MONITOR=1')
        for target in ('ddp-matched', 'diloco', 'sdp', 'c50'):
            self.assertEqual(make(target), make(target, *overrides))
        self.assertIn('-m osp_gpu run', make('ddp-matched'))
        self.assertIn('--preset', make('ddp'))
        self.assertEqual(make('ddp'), make('ddp-fast'))
        self.assertIn('scripts.ddp bench', make('ddp-bench'))
        self.assertIn('--microbatch "12"', make('ddp', *overrides))
        self.assertIn('--fused-ce "0"', make('ddp', *overrides))
        self.assertIn('--hardware "5090"', make('ddp', *overrides))
        self.assertIn('--ddp-monitor "1"', make('ddp', *overrides))

    def test_preset_overrides_and_other_models(self):
        self.assertEqual(tuned_spec(self.plan, preset=True, compile_ddp=False)[1]['microbatch_size'], 8)
        self.assertEqual(tuned_spec(self.plan, preset=True, fused_ce=False)[1]['microbatch_size'], 32)
        _, cfg = tuned_spec(self.plan, 16, 2, preset=True)
        self.assertEqual((cfg['microbatch_size'], cfg['evaluation_batch_size']), (16, 2))
        self.plan['model']['n_layer'] = 12
        self.assertEqual(tuned_spec(self.plan, preset=True), tuned_spec(self.plan))

    def test_5090_pair_detection(self):
        card = 'NVIDIA GeForce RTX 5090\n'
        with patch('subprocess.check_output', return_value=card * 2):
            self.assertTrue(has_5090_pair())
        with patch('subprocess.check_output', return_value=card + 'NVIDIA GeForce RTX 5070\n'):
            self.assertFalse(has_5090_pair())
        with patch('subprocess.check_output', side_effect=FileNotFoundError):
            self.assertFalse(has_5090_pair())

    def test_profile_plans_are_bounded_and_use_the_same_cache(self):
        profiles = list(plans(Path('/workspace')))
        self.assertEqual([resolve(s)[1]['P'] for _, s in profiles], [59299968, 151181184])
        self.assertEqual(profiles[0][1]['dataset'], profiles[1][1]['dataset'])
        for path, spec in profiles:
            self.assertEqual(path.name, 'r.json')
            self.assertEqual(set(spec['dataset']['splits']), {'train', 'monitor'})
            self.assertEqual(spec['dataset']['splits']['train']['max_bytes'], 128 * 2**20)
            self.assertEqual(spec['run']['steps'], 8)
            self.assertEqual(spec['run']['seconds'], 300)
            self.assertFalse(spec['run']['allow_data_reuse'])

    def test_5090_controls_are_ddp_only(self):
        for layers, expected in [(3, 128), (12, 48)]:
            self.plan['model']['n_layer'] = layers
            _, cfg = tuned_spec(self.plan, preset=True, rtx5090=True)
            self.assertEqual(cfg['microbatch_size'], expected)
            self.assertEqual(cfg['evaluation_batch_size'], 8)
            self.assertTrue(cfg['ddp_monitor'] and cfg['compile_ddp'] and cfg['fused_ce'])
            self.assertEqual(cfg['batch_size'], 512)
            self.assertEqual(cfg['evaluation_segments'], 1024)
            _, override = tuned_spec(self.plan, 8, 2, preset=True, rtx5090=True, ddp_monitor=False)
            self.assertEqual((override['microbatch_size'], override['evaluation_batch_size']), (8, 2))
            self.assertNotIn('ddp_monitor', override)
        self.plan['execution']['evaluation_segments'] = 1
        self.assertNotIn('ddp_monitor', tuned_spec(self.plan, preset=True, rtx5090=True)[1])
        with self.assertRaisesRegex(ValueError, 'segment for every rank'):
            tuned_spec(self.plan, ddp_monitor=True)
        for filename in ('o.json', 'd50.json', 'c50.json'):
            other = json.loads((PLANS / filename).read_text())
            other['execution']['ddp_monitor'] = True
            with self.assertRaisesRegex(ValueError, 'ddp_monitor'):
                resolve(other)

    def test_monitor_exact_coverage_and_weighted_mean(self):
        train = ProcessTraining.__new__(ProcessTraining)
        train.cfg = dict(num_workers=2, evaluation_segments=5, ddp_monitor=True,
                         model={'block_size': 4}, dataset={'tokenizer': {}}, devices=['cuda:0', 'cuda:1'])
        train.phase, train.step = 'RELEASED', 8
        train.workers = ['worker-0', 'worker-1']
        self.assertEqual([monitor_range(train.cfg, r) for r in range(2)], [(0, 2), (2, 5)])
        train.endpoint = Mock()
        parts = [({'metrics': dict(step=8, loss_sum=total, target_count=n)}, None)
                 for total, n in ((8., 8), (24., 12))]
        train.endpoint.receive.side_effect = parts
        value = train.evaluate('monitor')
        self.assertEqual(value['loss'], 32 / 20)
        self.assertEqual(value['target_count'], 20)
        self.assertEqual(value['assembly_seconds'], 0)
        self.assertEqual(train.endpoint.send.call_count, 2)
        train.endpoint.receive.side_effect = parts[:1] * 2
        with self.assertRaisesRegex(ValueError, 'invalid DDP monitor'):
            train.evaluate('monitor')

    def test_preview_creates_no_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = Path(tmp) / 'osp-plans/study'
            plan.mkdir(parents=True)
            (plan / 'r.json').write_text(json.dumps(self.plan))
            text = subprocess.check_output(['make', '-s', 'ddp', 'DDP_PREVIEW=1', 'DDP_HARDWARE=original', 'STUDY=study',
                                             f'PYTHON={sys.executable}', f'WORKSPACE={tmp}'], cwd=ROOT, text=True)
            actual = json.loads(text)
            self.assertTrue(actual['spec']['execution']['compile_ddp'])
            self.assertTrue(actual['spec']['execution']['fused_ce'])
            self.assertEqual(actual['spec']['training']['microbatch_size'], 64)
            self.assertEqual(actual['spec']['execution']['evaluation_batch_size'], 4)
            self.assertIn('study-ddp-tuned-', actual['experiment_dir'])
            self.assertFalse((Path(tmp) / 'osp-runs').exists())


@unittest.skipUnless(os.environ.get('OSP_RUN_CUDA_TESTS') == '1', 'CUDA tests require explicit opt-in')
class CompiledCUDA(unittest.TestCase):
    def test_fused_gradients_and_tail_with_tied_weight(self):
        import torch
        from torch.nn import functional as F
        from osp_gpu.fused_ce import fused_linear_ce, monitor_nll_sum
        # Uneven final tile, non-power-of-two vocab, shifted noncontiguous labels.
        torch.manual_seed(7)
        w = (torch.randn(1000, 128, device='cuda') * 0.1).requires_grad_()
        ids = torch.randint(1000, (17, 1025), device='cuda')
        x, y = ids[:, :-1], ids[:, 1:]
        h = torch.randn(17, 1024, 128, device='cuda', requires_grad=True)

        def compute(mode):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                z = h + F.embedding(x, w)
                if mode == 'fused':
                    loss = fused_linear_ce(z, w, y)
                else:
                    logits = F.linear(z, w).flatten(0, 1)
                    # The fused reduction is FP32. Autocast can round individual
                    # log probabilities to BF16 even when the result is FP32.
                    if mode == 'fp32':
                        logits = logits.float()
                    loss = F.cross_entropy(logits, y.reshape(-1))
            return loss.detach(), *torch.autograd.grad(loss * 0.125, (h, w))

        reference, actual = compute('fp32'), compute('fused')
        with torch.autocast('cuda', dtype=torch.bfloat16):
            monitor = monitor_nll_sum(h + F.embedding(x, w), w, y) / y.numel()
        torch.testing.assert_close(monitor.float(), reference[0], atol=2e-5, rtol=0)
        torch.testing.assert_close(actual[0], reference[0], atol=2e-5, rtol=0)
        eager = compute('eager')
        torch.testing.assert_close(actual[0], eager[0], atol=0.002, rtol=0)
        for comparison in (reference, eager):
            for gradient, expected in zip(actual[1:], comparison[1:]):
                self.assertLess(float((gradient - expected).norm() / expected.norm()), 0.005)
        for a, b in zip(actual, compute('fused')):
            self.assertTrue(torch.equal(a, b))

    def test_compiled_ddp_checkpoint_and_replay(self):
        self.check_checkpoint(False)

    def test_fused_ddp_checkpoint_and_replay(self):
        self.check_checkpoint(True)

    def check_checkpoint(self, fused):
        import torch
        from osp_gpu.data import prepare
        from osp_gpu.runtime import ProcessTraining
        if torch.cuda.device_count() < 2:
            self.skipTest('two CUDA devices required')
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split in ('train', 'monitor'):
                (root / split).write_text((split + ' compiled ddp\n') * 1000)
            data = {'source': 'local', 'format': 'text', 'splits': {
                split: {'files': [str(root / split)]} for split in ('train', 'monitor')}}
            prepare(root / 'cache', data)
            options = dict(kind='lm', arm='R', workers=2, batch_size=4, microbatch_size=2,
                           model={'n_layer': 1, 'n_embd': 64, 'n_head': 1, 'head_dim': 64, 'block_size': 32},
                           dataset=data, data_root=root / 'cache', evaluation_segments=5, evaluation_batch_size=2,
                           precision='bfloat16', attention_backend='flash', devices=['cuda:0', 'cuda:1'],
                           transport='nccl', gradient_backend='ddp', timeout=150)
            with ProcessTraining(**options) as eager:
                eager.advance()
                reference = eager.evaluate('monitor')['loss']
            with ProcessTraining(**options, compile_ddp=True, fused_ce=fused, ddp_monitor=True) as train:
                train.advance()
                before = train.state_hash()
                result = train.evaluate('monitor')
                self.assertEqual(result['target_count'], 5 * 32)
                self.assertAlmostEqual(result['loss'], reference, delta=0.002)
                self.assertEqual(before, train.state_hash())
                train.save(root / 'checkpoint', {})
                train.advance()
                states = train.inspect(include_state=True)
                self.assertEqual(states['worker-0']['state_hash'], states['worker-1']['state_hash'])
                expected = train.state_hash(states)
            with ProcessTraining(**options, compile_ddp=True, fused_ce=fused, ddp_monitor=True,
                                 checkpoint=root / 'checkpoint') as resumed:
                resumed.advance()
                self.assertEqual(resumed.state_hash(), expected)

"""Fast C4 presets, released-union monitoring and communication accounting."""
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from osp_gpu.config import configuration
from osp_gpu.evaluation import local_monitor
from osp_gpu.metrics import add_communication, communication, training_flops, training_transfer_bytes
from osp_gpu.models import parameter_map
from osp_gpu.run import resolve
from osp_gpu.runtime import ProcessTraining
from osp_gpu.scripts.methods import tuned_spec
from osp_gpu.scripts.prepare_methods_profile import plans
from osp_gpu.state import Worker, state_hash
from osp_gpu.transport import NCCLTransport


ROOT = Path(__file__).resolve().parents[2]


class MethodControls(unittest.TestCase):
    def test_presets_keep_method_model_and_effective_batch(self):
        for path, original in plans(Path('/workspace')):
            untouched = deepcopy(original)
            spec, cfg = tuned_spec(original, bench=True)
            self.assertEqual(untouched, original)
            self.assertEqual(set(spec['dataset']['splits']), {'monitor', 'train'})
            self.assertEqual(spec['experiment'], original['experiment'])
            self.assertEqual(cfg['H'], 1 if path.name == 'o.json' else 50)
            self.assertEqual(cfg['batch_size'], 512)
            self.assertEqual(cfg['evaluation_segments'], 1024)
            self.assertTrue(cfg['parallel_monitor'] and cfg['compile_local'])
            self.assertEqual(cfg['gradient_backend'], 'manual')
            self.assertEqual(spec['run']['steps'], 8 if path.name == 'o.json' else 50)
            self.assertEqual(spec['run']['max_sessions'], 1)
            self.assertFalse(spec['run']['allow_data_reuse'])
            self.assertNotIn('compile_local', resolve(original)[1])
            self.assertNotIn('parallel_monitor', resolve(original)[1])
            _, override = tuned_spec(original, microbatch=16, evaluation_batch=4, parallel_monitor=False)
            self.assertEqual((override['microbatch_size'], override['evaluation_batch_size']), (16, 4))
            self.assertNotIn('parallel_monitor', override)

    def test_incompatible_methods_and_limits(self):
        ddp = json.loads((ROOT / 'osp_gpu/configs/screening_c4/r.json').read_text())
        with self.assertRaises(ValueError):
            tuned_spec(ddp)
        for option in ('compile_local', 'parallel_monitor'):
            with self.assertRaisesRegex(ValueError, option):
                resolve({**ddp, 'execution': {**ddp['execution'], option: True}})
        _, plan = next(plans(Path('/workspace')))
        plan['run']['quality_target'] = 3.5
        with self.assertRaisesRegex(ValueError, 'fixed plan'):
            tuned_spec(plan, bench=True)
        plan['execution'].update(parallel_monitor=True, concurrent=False)
        with self.assertRaisesRegex(ValueError, 'concurrent'):
            resolve(plan)

    def test_make_preview_and_matched_isolation(self):
        with tempfile.TemporaryDirectory() as workspace:
            for path, spec in plans(Path(workspace)):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(spec))
            for name, arm in [('diloco', 'D50'), ('sdp', 'O'), ('c50', 'C50')]:
                args = ['make', '-s', f'PYTHON={sys.executable}', f'WORKSPACE={workspace}',
                        'STUDY=profile-methods-60m-seed7', 'LM_PREVIEW=1', 'LM_MICROBATCH=16']
                launch = json.loads(subprocess.check_output([*args, name + '-bench'], cwd=ROOT))
                self.assertEqual(launch['spec']['experiment']['arm'], arm)
                self.assertEqual(launch['spec']['training']['microbatch_size'], 16)
                self.assertIn('-bench-', launch['experiment_dir'])
                matched = subprocess.check_output([*args, '-n', name], cwd=ROOT, text=True)
                self.assertNotIn('scripts.methods', matched)
            self.assertFalse((Path(workspace) / 'osp-runs').exists())

    def test_union_uses_private_blocks_and_keeps_worker_state(self):
        for arm in ('O', 'C2'):
            cfg = configuration('lm', arm, workers=4, evaluation_segments=9,
                                model={'n_layer': 4, 'n_embd': 8,
                                'n_head': 2, 'block_size': 4},
                                assignment={'strategy': 'explicit',
                                            'block_holders': [[0, 1], [0, 3], [1, 2], [2, 3]]})
            cfg.update(monitor_rank=0, research_metrics=True)
            ranks = [Worker(cfg, rank) for rank in range(4)]
            # Non-initial values make an accidentally fresh private block detectable.
            with torch.no_grad():
                ranks[1].params['blocks.2.fc1.weight'].add_(0.25)
                if ranks[1].x:
                    ranks[1].x['blocks.2.fc1.weight'].copy_(ranks[1].params['blocks.2.fc1.weight'])
            expected = {k: ranks[owners[0]].params[k] for k, owners in cfg['holders'].items()}
            parts = []
            for rank, worker in enumerate(ranks):
                before = state_hash(worker)
                missing = iter((k, hs[0]) for k, hs in cfg['holders'].items()
                               if 0 not in hs and rank in (0, hs[0]))
                def transfer(target, owner):
                    name, source = next(missing)
                    self.assertEqual(owner, source)
                    if rank:
                        self.assertTrue(torch.equal(target, expected[name]))
                    else:
                        target.copy_(expected[name])
                def score(model, stream, config, device_rank, *, slice_rank=None):
                    self.assertEqual(device_rank, rank)
                    if slice_rank is None:
                        self.assertIs(model, worker.model)
                        slice_rank = rank
                    else:
                        self.assertEqual(rank, 0)
                        self.assertIs(model.head.weight, model.embedding.weight)
                        self.assertEqual(set(parameter_map(model)), set(expected))
                        for k, v in parameter_map(model).items():
                            self.assertTrue(torch.equal(v, expected[k]))
                    n = [8, 8, 8, 12][slice_rank]
                    return dict(loss_sum=(slice_rank+1.)*n, target_count=n)
                with patch('osp_gpu.evaluation.replica_monitor', side_effect=score) as evaluate:
                    metrics = local_monitor(worker, None, SimpleNamespace(transfer_monitor=transfer))
                self.assertEqual(evaluate.call_count, 5 if rank == 0 else 1)
                self.assertEqual(metrics['target_count'], 36 if rank == 0 else 0)
                parts.append(({'metrics': dict(metrics, step=0)}, None))
                self.assertIsNone(next(missing, None))
                self.assertEqual(state_hash(worker), before)
            train = ProcessTraining.__new__(ProcessTraining)
            train.cfg = dict(cfg, parallel_monitor=True)
            train.phase, train.step, train.snapshot_count = 'RELEASED', 0, 0
            train.workers = cfg['workers']
            train.endpoint = Mock()
            train.endpoint.receive.side_effect = parts
            result = train.evaluate('monitor')
            self.assertEqual(result['loss'], 96/36)
            self.assertEqual(result['full_slice_losses'], [1., 2., 3., 4.])
            self.assertEqual(result['diagnostic_target_count'], result['target_count'])
            self.assertEqual(result['monitor_missing_blocks'], [2, 3])
            self.assertEqual(result['monitor_rank'], 0)
            parts[1][0]['metrics']['target_count'] = 8
            train.endpoint.receive.side_effect = parts
            with self.assertRaisesRegex(ValueError, 'invalid parallel monitor'):
                train.evaluate('monitor')

    def test_training_budget_independent_of_evaluator(self):
        for arm in ('C200', 'O', 'D200'):
            cfg = configuration('lm', arm, workers=4, model={'n_layer': 12}, precision='bfloat16',
                                devices=[f'cuda:{i}' for i in range(4)], transport='nccl')
            scheduled = dict(cfg, parallel_monitor=True, evaluation_segments=512,
                             nccl_monitor_operand_bytes_per_evaluation=8*(cfg['P']-cfg['P_i'][0]))
            sync = cfg['socket_training_payload_bytes_per_round'] + (48 if arm == 'O' else 0)
            self.assertEqual(training_transfer_bytes(scheduled, 0), 0)
            self.assertEqual(training_transfer_bytes(scheduled, 410), (410//cfg['H'])*sync)
            self.assertEqual(training_flops(cfg, 410), training_flops(scheduled, 410))

    def test_monitor_operands_are_counted_once_and_survive_resume(self):
        transport = NCCLTransport.__new__(NCCLTransport)
        transport.cfg = {'parallel_monitor': True, 'monitor_rank': 0}
        stats = dict(by_category={}, payload_by_category={})
        train = SimpleNamespace(cfg=transport.cfg, endpoint=Mock())
        train.endpoint.stats.return_value = stats
        workers = {}
        with (patch('osp_gpu.transport.dist.send') as send, patch('osp_gpu.transport.dist.recv') as recv,
              patch('osp_gpu.transport.dist.all_reduce')):
            for rank in range(2):
                transport.rank = rank
                transport.calls = transport.monitor_calls = transport.operand_bytes = transport.monitor_bytes = 0
                transport._sum(torch.zeros(3), None)
                transport.transfer_monitor(torch.zeros(4), 1)
                workers[f'worker-{rank}'] = dict(stats=dict(stats, collectives=transport.stats()))
            self.assertEqual(send.call_args.kwargs, {'dst': 0})
            self.assertEqual(recv.call_args.kwargs, {'src': 1})
        counts = communication(train, workers)
        self.assertEqual(counts['nccl_monitor_send_bytes'], 16)
        self.assertEqual(counts['nccl_monitor_receive_bytes'], 16)
        self.assertEqual(counts['nccl_monitor_operand_bytes'], 32)
        self.assertEqual(counts['nccl_collective_operand_bytes'], 56)
        self.assertEqual(counts['nccl_training_operand_bytes'], 24)
        resumed = add_communication(counts, counts)
        self.assertEqual(resumed['nccl_monitor_calls'], 4)
        self.assertEqual(resumed['nccl_training_operand_bytes'], 48)
        self.assertEqual(resumed['nccl_monitor_operand_bytes'], 64)
        self.assertEqual(resumed['nccl_monitor_send_bytes'], 32)
        self.assertEqual(resumed['nccl_monitor_receive_bytes'], 32)
        self.assertEqual(resumed['nccl_collective_operand_bytes'], 112)

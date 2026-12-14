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
from osp_gpu.metrics import add_communication, communication
from osp_gpu.models import parameter_map
from osp_gpu.run import resolve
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
            cfg = configuration('lm', arm, workers=2, model={'n_layer': 3, 'n_embd': 8,
                                'n_head': 2, 'block_size': 4},
                                assignment={'strategy': 'explicit', 'block_holders': [[0, 1], [0], [1]]})
            ranks = [Worker(cfg, rank) for rank in range(2)]
            # Non-initial values make an accidentally fresh private block detectable.
            with torch.no_grad():
                ranks[1].params['blocks.2.fc1.weight'].add_(0.25)
                if ranks[1].x:
                    ranks[1].x['blocks.2.fc1.weight'].copy_(ranks[1].params['blocks.2.fc1.weight'])
            expected = {k: ranks[owners[0]].params[k] for k, owners in cfg['holders'].items()}
            for worker in ranks:
                before = state_hash(worker)
                missing = iter((k, hs[0]) for k, hs in cfg['holders'].items() if len(hs) == 1)
                def broadcast(target, owner):
                    name, source = next(missing)
                    self.assertEqual(owner, source)
                    if owner == worker.worker_id:
                        self.assertTrue(torch.equal(target, expected[name]))
                    else:
                        target.copy_(expected[name])
                with patch('osp_gpu.evaluation.replica_monitor', return_value={}) as evaluate:
                    local_monitor(worker, None, SimpleNamespace(broadcast_monitor=broadcast))
                self.assertIsNone(next(missing, None))
                full = evaluate.call_args.args[0]
                self.assertIs(full.head.weight, full.embedding.weight)
                self.assertEqual(set(parameter_map(full)), set(expected))
                for k, v in parameter_map(full).items():
                    self.assertTrue(torch.equal(v, expected[k]))
                self.assertEqual(state_hash(worker), before)

    def test_monitor_operands_are_counted_once_and_survive_resume(self):
        transport = NCCLTransport.__new__(NCCLTransport)
        transport.cfg = {'parallel_monitor': True}
        transport.calls = transport.monitor_calls = transport.operand_bytes = transport.monitor_bytes = 0
        with patch('osp_gpu.transport.dist.broadcast') as broadcast, patch('osp_gpu.transport.dist.all_reduce'):
            transport._sum(torch.zeros(3), None)
            transport.broadcast_monitor(torch.zeros(4), 1)
            broadcast.assert_called_once()
        stats = dict(by_category={}, payload_by_category={})
        train = SimpleNamespace(cfg=transport.cfg, endpoint=Mock())
        train.endpoint.stats.return_value = stats
        worker = dict(stats=dict(stats, collectives=transport.stats()))
        counts = communication(train, {'worker-0': worker, 'worker-1': worker})
        self.assertEqual(counts['nccl_monitor_operand_bytes'], 32)
        self.assertEqual(counts['nccl_collective_operand_bytes'], 56)
        self.assertEqual(counts['nccl_training_operand_bytes'], 24)
        resumed = add_communication(counts, counts)
        self.assertEqual(resumed['nccl_monitor_calls'], 4)
        self.assertEqual(resumed['nccl_training_operand_bytes'], 48)
        self.assertEqual(resumed['nccl_monitor_operand_bytes'], 64)
        self.assertEqual(resumed['nccl_collective_operand_bytes'], 112)

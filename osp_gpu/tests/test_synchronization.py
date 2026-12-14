"""Synthetic tensor and protocol checks. No dataset, process group or training job."""
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from osp_gpu.algorithms import local_steps, synchronize_round
from osp_gpu.config import configuration
from osp_gpu.evaluation import evaluation_loss
from osp_gpu.runtime import ProcessTraining
from osp_gpu.state import finite
from osp_gpu.transport import NCCLTransport
from osp_gpu.worker import worker_main


@contextmanager
def count_reads():
    """Count explicit scalar transfers and tensor truth tests on CPU test doubles."""
    calls = []
    item, truth, values = torch.Tensor.item, torch.Tensor.__bool__, torch.Tensor.tolist

    def track(kind, original):
        def read(tensor):
            calls.append(kind)
            return original(tensor)
        return read

    with patch.object(torch.Tensor, 'item', track('item', item)), \
         patch.object(torch.Tensor, '__bool__', track('bool', truth)), \
         patch.object(torch.Tensor, 'tolist', track('tolist', values)):
        yield calls


def fixture(arm, microbatch=2, ddp=False):
    cfg = configuration('residual', arm, workers=1, batch_size=5, microbatch_size=microbatch)
    if ddp:
        cfg['gradient_backend'] = 'ddp'
    scores = torch.tensor([[1., 2.], [3., 1.], [0., 2.], [2., 1.], [1., -2.]])
    targets = torch.tensor([0, 1, 0, 1, 0])
    scale = torch.tensor(1., requires_grad=True)
    model = Mock(side_effect=lambda x: x * scale)
    model.parameters.return_value = [scale]
    model.no_sync.side_effect = nullcontext
    opt = Mock(param_groups=[{}], state={})
    opt.zero_grad.side_effect = lambda **kwargs: setattr(scale, 'grad', None)
    worker = SimpleNamespace(cfg=cfg, worker_id=0, device='cpu', model=model, opt=opt,
                             params={'scale': scale}, clipped=0)
    stream = Mock()
    stream.batch_for.return_value = (scores, targets)
    return worker, stream


class Synchronization(unittest.TestCase):
    def test_reads_scale_with_updates_instead_of_microbatches(self):
        for arm, ddp in [('R', True), ('R', False), ('O', False), ('D2', False),
                         ('C2', False), ('A2', False)]:
            with self.subTest(arm=arm, ddp=ddp):
                reads = []
                for size in (1, 2, 5):
                    worker, stream = fixture(arm, size, ddp)
                    count = worker.cfg['H']
                    with count_reads() as calls:
                        result = local_steps(worker, stream, 0, count)
                    reads.append(calls)
                    x, y = stream.batch_for.return_value
                    expected = sum((torch.nn.functional.cross_entropy(a, b) * (len(a) / len(x))).item()
                                   for a, b in zip(x.split(size), y.split(size)))
                    self.assertEqual(result['losses']['mean'], expected)
                    self.assertEqual(result['losses']['count'], count)
                    self.assertEqual(worker.model.no_sync.call_count, (4 // size) if ddp else 0)
                    self.assertEqual(worker.opt.step.call_count, count if worker.cfg['local_updates'] else 0)
                self.assertEqual(reads[0], reads[1])
                self.assertEqual(reads[1], reads[2])
                if not worker.cfg['local_updates']:
                    self.assertEqual(reads[0], ['item'])

    def test_nonfinite_microbatch_and_gradient_stop_before_step(self):
        for arm in ('R', 'O', 'D2', 'C2', 'A2'):
            with self.subTest(arm=arm):
                worker, stream = fixture(arm)
                stream.batch_for.return_value[0][0, 0] = float('nan')
                with self.assertRaisesRegex(ValueError, 'nonfinite loss'):
                    local_steps(worker, stream, 0, worker.cfg['H'])
                worker.opt.step.assert_not_called()
        worker, stream = fixture('D2')
        worker.params['scale'].register_hook(lambda grad: grad * float('inf'))
        with self.assertRaisesRegex(ValueError, 'nonfinite gradient norm'):
            local_steps(worker, stream, 0, 2)
        worker.opt.step.assert_not_called()

    def test_local_norm_and_clipping_counts(self):
        for threshold in (None, 0.001, 10.):
            worker, stream = fixture('C2')
            worker.cfg['grad_clip_norm'] = threshold
            result = local_steps(worker, stream, 0, 2)
            norm = result['norms']['mean']
            self.assertGreater(norm, 0.001)
            self.assertLess(norm, 10.)
            self.assertEqual(worker.clipped, 2 if threshold == 0.001 else 0)
            self.assertEqual(worker.opt.step.call_count, 2)

    def test_batch_finite_check_and_rejection_before_transport(self):
        params = {str(i): torch.ones(1) for i in range(20)}
        worker = SimpleNamespace(params=params, opt=Mock(state={p: {'step': torch.tensor(1.)}
                                                                 for p in params.values()}),
                                 cfg={'local_updates': False})
        with count_reads() as calls:
            finite(worker)
        self.assertEqual(calls, ['bool', 'bool'])
        worker.opt.state[params['15']]['step'].fill_(float('inf'))
        with self.assertRaisesRegex(ValueError, 'optimizer state'):
            finite(worker)
        for p in params.values():
            p.grad = torch.ones_like(p)
        params['19'].grad.fill_(float('nan'))
        transport = Mock()
        with self.assertRaisesRegex(ValueError, 'synchronization input'):
            synchronize_round(worker, transport)
        transport.mean.assert_not_called()

    def test_evaluation_reads_once_and_weights_by_target_count(self):
        worker, stream = fixture('R')
        x, y = stream.batch_for.return_value
        batches = list(zip(x.split(2), y.split(2)))
        expected = sum(torch.nn.functional.cross_entropy(a, b, reduction='sum').item()
                       for a, b in batches) / len(y)
        with count_reads() as calls:
            result = evaluation_loss(lambda x: x, batches, worker.cfg, 'cpu')
        self.assertEqual(calls, ['item'])
        self.assertEqual(result, (expected, len(y)))
        x[0, 0] = float('nan')
        with self.assertRaisesRegex(ValueError, 'nonfinite evaluation'):
            evaluation_loss(lambda x: x, batches, worker.cfg, 'cpu')

    def test_nccl_wait_and_clipping_no_device_barrier(self):
        cfg = {'devices': ['cpu'], 'holders': {}, 'num_workers': 1}
        with patch('osp_gpu.transport.dist.init_process_group'), \
             patch('osp_gpu.transport.dist.all_reduce') as reduce, \
             patch('torch.cuda.synchronize') as barrier:
            transport = NCCLTransport(0, cfg, 'unused', 1)
            squares = {'a': torch.tensor(9.), 'b': torch.tensor(16.)}
            self.assertEqual(transport.clipping_factor(squares)['norm'], 5.)
            self.assertEqual(transport.clipping_factor({})['norm'], 0.)
            self.assertEqual(reduce.return_value.wait.call_count, 2)
            self.assertEqual(transport.stats()['collective_operand_bytes'], 16)
            barrier.assert_not_called()

    def test_release_requires_all_workers_at_the_expected_step(self):
        train = ProcessTraining.__new__(ProcessTraining)
        train.cfg = {'H': 50}
        train.workers = ['worker-0', 'worker-1']
        train.concurrent = True
        train.step = train.round = 0
        train.phase = 'RELEASED'
        train.endpoint = Mock()
        def receive(peer, phase):
            step = 49 if peer == 'worker-1' and phase == 'PREPARED' else 50
            return {'step': step}, None
        train.endpoint.receive.side_effect = receive
        with self.assertRaisesRegex(ValueError, 'prepared step mismatch'):
            train.advance()
        self.assertEqual((train.phase, train.step, train.round), ('FAILED', 0, 0))
        self.assertNotIn('RELEASE', [c.args[1] for c in train.endpoint.send.call_args_list])

    def test_worker_release_and_monitoring_without_tensor_hashes(self):
        cfg = configuration('residual', 'D2', workers=1)
        cfg['data_hash'] = 'test'
        for release in ({'workers': [], 'step': 2}, {'workers': cfg['workers'], 'step': 1},
                        {'workers': cfg['workers'], 'step': 2}):
            with self.subTest(release=release):
                commands = [({'count': 2}, 'LOCAL'), ({}, 'REDUCE'), (release, 'RELEASE'),
                            ({'include_state': False}, 'INSPECT'), ({}, 'STOP')]
                endpoint = Mock()
                endpoint.stats.return_value = {}
                def receive(*args):
                    command, endpoint.last_phase = commands.pop(0)
                    return command, None
                endpoint.receive.side_effect = receive
                stream = SimpleNamespace(manifest={'hash': 'test'})
                with (patch('osp_gpu.worker.setup'), patch('osp_gpu.worker.Worker') as worker,
                      patch('osp_gpu.worker.Endpoint', return_value=endpoint), patch('osp_gpu.worker.validate'),
                      patch('osp_gpu.worker.Stream.from_config', return_value=stream),
                      patch('osp_gpu.worker.make_transport'), patch('osp_gpu.worker.inventory'),
                      patch('osp_gpu.worker.memory', return_value={'rss_peak_bytes': 1}),
                      patch('osp_gpu.worker.local_steps', return_value={'step': 2}),
                      patch('osp_gpu.worker.synchronize_round', return_value={}),
                      patch('osp_gpu.state.tensor_hash', side_effect=AssertionError('unexpected model hash'))):
                    worker.return_value.params = {'w': torch.ones(1)}
                    if release['step'] != 2 or not release['workers']:
                        with self.assertRaisesRegex(ValueError, 'incomplete release'):
                            worker_main(0, {}, 'test', cfg, 1, None, None, 0, None)
                        worker.return_value.release.assert_not_called()
                    else:
                        worker_main(0, {}, 'test', cfg, 1, None, None, 0, None)
                        worker.return_value.release.assert_called_once_with({})
                        endpoint.send.assert_any_call('coordinator', 'PREPARED', {'step': 2})
                        self.assertIsNone(endpoint.send.call_args.args[2]['state_hash'])

"""Independent catalog arithmetic and transport counters without GPU execution."""
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from osp_gpu.comparison import specifications
from osp_gpu.metrics import evaluation_flops, nccl_training_bytes_by_rank, training_flops
from osp_gpu.models import Model, parameter_map
from osp_gpu.run import resolve
from osp_gpu.tensorboard_compare import comparison_metrics
from osp_gpu.transport import NCCLTransport, counted_ddp_allreduce


class Accounting(unittest.TestCase):
    def test_four_worker_training_and_full_model_evaluation(self):
        for scale, d, a, hidden in [('150M', 896, 1024, 2432), ('400M', 1536, 1536, 4096)]:
            # Tied token/output matrix and final RMS scale. Each block has
            # QKV + output, gate/up/down, and two RMS scales.
            shared = d * (32000 + 1)
            block = 4*d*a + 3*d*hidden + 2*d
            full = shared + 12*block
            block_flops = 8*d*a + 6*d*hidden + 4*1024*a
            head_flops = 2*d*32000
            specs = specifications('screening', 400, 3600, '/no/data', workers=4, model_scale=scale)
            for arm, spec in specs.items():
                with self.subTest(scale=scale, arm=arm):
                    cfg = resolve(spec)[1]
                    replicas = 4 if arm in ('R', 'D50') else 2
                    local = shared + 3*replicas*block
                    self.assertEqual(cfg['P'], full)
                    self.assertEqual(cfg['P_i'], [local] * 4)
                    self.assertEqual(cfg['socket_training_payload_bytes_per_round'],
                                     8 * (3*shared + 12*(replicas-1)*block))
                    delta = arm in ('D50', 'C50')
                    self.assertEqual(cfg['nccl_training_operand_bytes_per_round'],
                                     16*local + (0 if delta else 32))
                    forward = 4*512*1024 * (3*replicas*block_flops + head_flops)
                    # One round of deltas vs 50 rounds of gradients.
                    sync = 33*shared + (8*replicas+1)*12*block if delta else (
                        50 * (8*shared + (replicas+4)*12*block))
                    expected = 50*(3*forward + 16*4*local) + sync
                    self.assertEqual(training_flops(cfg, 50), expected)
                    self.assertEqual(training_flops(cfg, 400), 8*expected)
                    self.assertEqual(evaluation_flops(cfg, 1024**2), 1024**2 * (12*block_flops + head_flops))
                    point = comparison_metrics(cfg, dict(step=50, split='monitor', target_count=1024**2, loss=1.))
                    self.assertEqual(point['Budget/estimated_training_TFLOPs'], expected/1e12)

    @unittest.skipUnless(os.environ.get('OSP_RUN_MODEL_TESTS') == '1', 'model tests require opt-in')
    def test_matrix_estimates_match_pytorch_forward_and_backward(self):
        from torch.nn.attention import SDPBackend, sdpa_kernel
        from torch.utils.flop_counter import FlopCounterMode

        for scale in ('150M', '400M'):
            specs = specifications('screening', 400, 3600, '/no/data', workers=4, model_scale=scale)
            for arm in ('D50', 'C50'):
                cfg = resolve(specs[arm])[1]
                # One sequence on a representative rank. Math SDPA matches
                # the dense attention convention used by the structural ledger.
                with self.subTest(scale=scale, arm=arm), torch.device('meta'), sdpa_kernel(SDPBackend.MATH):
                    model = Model(cfg['model'], 0, block_holders=cfg['block_holders'])
                    with FlopCounterMode(display=False) as counter:
                        logits = model(torch.empty(1, 1024, dtype=torch.long))
                        forward = counter.get_total_flops()
                        logits.sum().backward()
                    if arm == 'D50':
                        self.assertEqual(forward, evaluation_flops(cfg, 1024))
                    matrices = counter.get_total_flops() * 4 * 512 * 50
                    owned = sum(cfg['P_i'])
                    self.assertEqual(training_flops(cfg, 50), matrices + 50*16*owned + 8*owned + cfg['P'])

    @unittest.skipUnless(os.environ.get('OSP_RUN_MODEL_TESTS') == '1', 'model tests require opt-in')
    @torch.no_grad()
    def test_catalog_weights_match_transport_counters(self):
        # Real projection shapes and accounting code. Replace only the distributed
        # backend and use meta tensors to avoid allocating the large models.
        for scale in ('150M', '400M'):
            specs = specifications('screening', 400, 3600, '/no/data', workers=4, model_scale=scale)
            for arm, spec in specs.items():
                cfg = resolve(spec)[1]
                for rank, expected in enumerate(nccl_training_bytes_by_rank(cfg)):
                    with self.subTest(scale=scale, arm=arm, rank=rank), torch.device('meta'):
                        model = Model(cfg['model'], rank, block_holders=cfg['block_holders'])
                        params = parameter_map(model)
                        self.assertEqual({n: list(p.shape) for n, p in params.items()},
                                         {n: s for n, s in cfg['shapes'].items() if rank in cfg['holders'][n]})
                    with patch('osp_gpu.transport.dist.init_process_group'), patch('osp_gpu.transport.dist.new_group'), \
                         patch('osp_gpu.transport.dist.all_reduce'), patch('osp_gpu.transport.allreduce_hook'):
                        transport = NCCLTransport(rank, dict(cfg, devices=['cpu']*4), 'unused', 1)
                        if arm == 'R':
                            bucket = torch.empty(sum(p.numel() for p in params.values()), device='meta')
                            counted_ddp_allreduce(transport, SimpleNamespace(buffer=lambda: bucket))
                        else:
                            for name, param in params.items():
                                transport.mean(name, param, 'GRAD' if arm == 'O' else 'DELTA')
                        if arm in ('R', 'O'):
                            transport.clipping_factor({})
                        self.assertEqual(transport.stats()['collective_operand_bytes'], expected)

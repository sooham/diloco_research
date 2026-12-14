"""CUDA validation to run explicitly on a GPU host, never during preparation."""
import os
from pathlib import Path
import tempfile
import unittest
import torch
from osp_gpu.inference import CachedDecoder
from osp_gpu.models import make_model, model_config
from osp_gpu.runtime import ProcessTraining

ENABLED = os.environ.get('OSP_RUN_CUDA_TESTS') == '1'


@unittest.skipUnless(ENABLED and torch.cuda.is_available(), 'explicit CUDA-test opt-in and CUDA required')
class CUDA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

    def test_streaming_finite_checks_and_cpu_counters(self):
        from osp_gpu.state import check_finite
        x = torch.full((129, 1025), torch.finfo(torch.float32).max, device='cuda')
        x[0, 0] *= -1
        counter = torch.tensor(1.)
        group = [x.T, torch.empty(0, device='cuda'), counter, x[0].bfloat16().zero_()]
        check_finite(iter(group), 'invalid')
        for value in (x[0, 1], x[64, 512], x[-1, -1], counter, group[-1][-1]):
            for bad in (float('nan'), float('inf'), -float('inf')):
                value.fill_(bad)
                with self.assertRaisesRegex(ValueError, 'invalid'):
                    check_finite(iter(group), 'invalid')
                value.zero_()
        check_finite(iter(group), 'invalid')
        with self.assertRaisesRegex(ValueError, 'invalid'):
            check_finite([x, None], 'invalid')

    @torch.inference_mode()
    def test_bf16_flash_cached_decoding_at_catalog_widths(self):
        from torch.nn.attention import SDPBackend, sdpa_kernel
        # Keep the catalog projection dimensions and head layout in a one-block fixture.
        for width, heads, dim in ((896, 16, 64), (1536, 12, 128)):
            cfg = model_config(n_layer=1, n_embd=width, n_head=heads, head_dim=dim, block_size=128)
            model = make_model(cfg, device='cuda:0').eval().bfloat16()
            model.tie_weights()
            tokens = torch.arange(128, device='cuda:0').reshape(2, 64)
            with self.subTest(width=width), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                expected = model(tokens)
                decode = CachedDecoder(model)
                actual = [decode(tokens[:, :60])]
                actual.extend(decode(tokens[:, i:i+1]) for i in range(60, 64))
                actual = torch.stack(actual, dim=1)
                self.assertEqual(actual.dtype, torch.bfloat16)
                # Flash prefill and length-one decode can use different reduction orders.
                relative = (actual.float() - expected[:, 59:].float()).norm() / expected[:, 59:].float().norm()
                self.assertLess(relative.item(), .02)

    def test_single_gpu_all_families_and_exact_restart(self):
        for arm in ('R', 'O', 'D3', 'C3', 'A3'):
            with self.subTest(arm=arm), tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / 'checkpoint'
                options = dict(kind='residual', arm=arm, devices=['cuda:0'] * 4,
                               evaluation_device='cuda:0', transport='socket', concurrent=False)
                with ProcessTraining(**options) as train:
                    train.advance()
                    train.save(path, {})
                    train.advance()
                    expected = train.state_hash()
                    self.assertEqual(train.evaluate('validation')['device'], 'cuda:0')
                with ProcessTraining(**options, checkpoint=path) as resumed:
                    resumed.advance()
                    self.assertEqual(expected, resumed.state_hash())

    @unittest.skipUnless(ENABLED and torch.cuda.device_count() >= 4, 'four GPUs required')
    def test_nccl_matches_socket_with_tolerance(self):
        devices = [f'cuda:{i}' for i in range(4)]
        for arm in ('R', 'O', 'D3', 'C3', 'A3'):
            with self.subTest(arm=arm), tempfile.TemporaryDirectory() as folder:
                paths = {}
                for backend in ('socket', 'nccl'):
                    paths[backend] = Path(folder) / backend
                    with ProcessTraining('residual', arm, devices=devices, transport=backend) as train:
                        train.advance()
                        train.save(paths[backend], {})
                        inspection = train.inspect()
                        if backend == 'nccl':
                            self.assertGreater(sum(inspection[f'worker-{i}']['stats']['collectives']['collective_operand_bytes'] for i in range(4)), 0)
                for rank in range(4):
                    left = torch.load(paths['socket'] / f'worker-{rank}.pt', map_location='cpu', weights_only=True)
                    right = torch.load(paths['nccl'] / f'worker-{rank}.pt', map_location='cpu', weights_only=True)
                    for group in ('parameters', 'x', 'b'):
                        self.assertEqual(set(left[group]), set(right[group]))
                        for name in left[group]:
                            torch.testing.assert_close(left[group][name], right[group][name], rtol=1e-4, atol=1e-5)
                    self.assertEqual(left['optimizer']['param_groups'], right['optimizer']['param_groups'])
                    for key, state in left['optimizer']['state'].items():
                        for name, value in state.items():
                            torch.testing.assert_close(value, right['optimizer']['state'][key][name], rtol=1e-4, atol=1e-5)

    @unittest.skipUnless(ENABLED and torch.cuda.device_count() >= 4, 'four GPUs required')
    def test_nccl_exact_same_backend_restart(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'checkpoint'
            options = dict(kind='residual', arm='C3', devices=[f'cuda:{i}' for i in range(4)], transport='nccl')
            with ProcessTraining(**options) as train:
                train.advance()
                train.save(path, {})
                train.advance()
                expected = train.state_hash()
            with ProcessTraining(**options, checkpoint=path) as resumed:
                resumed.advance()
                self.assertEqual(expected, resumed.state_hash())

    @unittest.skipUnless(ENABLED and torch.cuda.device_count() >= 2, 'two GPUs required')
    def test_two_rank_irregular_nccl_restart(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'checkpoint'
            options = dict(kind='residual', arm='C2', workers=2, devices=['cuda:0', 'cuda:1'], transport='nccl',
                           model={'n_layer': 3, 'n_embd': 24},
                           assignment={'strategy': 'explicit', 'block_holders': [[0], [1], [0, 1]]})
            with ProcessTraining(**options) as train:
                train.advance()
                train.save(path, {})
                train.advance()
                expected = train.state_hash()
            with ProcessTraining(**options, checkpoint=path) as resumed:
                resumed.advance()
                self.assertEqual(resumed.state_hash(), expected)

"""Opt-in tests. Set OSP_RUN_MODEL_TESTS=1 on the intended validation host."""
import os
import math
import unittest
from unittest.mock import patch
import torch
from torch.nn import functional as F
from osp_gpu.inference import CachedDecoder
from osp_gpu.models import Model, make_model, model_config, parameter_map
from osp_gpu.ownership import manifest
from osp_gpu.tests.reference import original
from osp_gpu.config import configuration
from osp_gpu.algorithms import synchronize_round
from osp_gpu.optim import optimizer
from osp_gpu.state import Worker


@unittest.skipUnless(os.environ.get('OSP_RUN_MODEL_TESTS') == '1', 'model execution requires explicit opt-in')
class Models(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_original_initialization_outputs_gradients_and_names(self):
        for kind in ('lm', 'residual'):
            for coverage in (.5, .75, 1):
                for rank in range(4):
                    with self.subTest(kind=kind, coverage=coverage, rank=rank):
                        old = original.make_model(kind, rank, coverage, 7)
                        options = (dict(position_encoding='learned', norm='layernorm', activation='gelu',
                                        linear_bias=True, residual_init='standard')
                                   if kind == 'lm' else {})
                        new = make_model(model_config(kind, **options), rank, coverage, 7)
                        self.assertEqual(list(old.state_dict()), list(new.state_dict()))
                        for name, value in old.state_dict().items():
                            self.assertTrue(torch.equal(value, new.state_dict()[name]), name)
                        x = torch.arange(9).reshape(1, 9) if kind == 'lm' else torch.ones(2, 16)
                        self.assertTrue(torch.equal(old(x), new(x)))
                        old(x).square().sum().backward()
                        new(x).square().sum().backward()
                        for name, parameter in parameter_map(old).items():
                            self.assertTrue(torch.equal(parameter.grad, parameter_map(new)[name].grad), name)

    def test_manifest_matches_allocated_parameters_for_both_presets(self):
        for size in ('tiny', 'small'):
            config = model_config('lm', size)
            for coverage in (.5, .75, 1):
                declared = manifest(config, coverage)
                for rank in range(4):
                    with torch.device('meta'):
                        model = Model(config, rank, coverage)
                    expected = {n: shape for n, shape in declared['shapes'].items() if rank in declared['holders'][n]}
                    self.assertEqual({n: list(p.shape) for n, p in parameter_map(model).items()}, expected)
                    self.assertIs(model.head.weight, model.embedding.weight)

    def test_rotary_queries_keys_and_unchanged_values(self):
        cfg = model_config(n_layer=1, n_embd=12, n_head=2, head_dim=4, block_size=9, rope_theta=100.)
        model = make_model(cfg)
        block = model.blocks['0']
        self.assertNotIn('rope', model.state_dict())
        self.assertEqual(model.rope.dtype, torch.float32)
        x = torch.randn(2, 7, 12)
        q, k, v = block.qkv(x).reshape(2, 7, 3, 2, 4).permute(2, 0, 3, 1, 4).unbind()
        angles = torch.arange(7)[:, None] * torch.tensor([1., 0.1])
        rotation = torch.polar(torch.ones_like(angles), angles)
        with patch.object(F, 'scaled_dot_product_attention', wraps=F.scaled_dot_product_attention) as sdpa:
            block.attention(x, model.rope)
        query, key, value = sdpa.call_args.args
        for before, after in ((q, query), (k, key)):
            pairs = torch.view_as_complex(before.unflatten(-1, (2, 2)))
            expected = torch.view_as_real(pairs * rotation).flatten(-2)
            torch.testing.assert_close(after, expected)
        self.assertTrue(torch.equal(v, value))
        self.assertTrue(sdpa.call_args.kwargs['is_causal'])

    def test_bias_free_and_global_residual_scaling_for_unequal_depth_holders(self):
        cfg = model_config(n_layer=12, n_embd=24, n_head=3)
        full = make_model(cfg, seed=7)
        unscaled = make_model({**cfg, 'residual_init': 'standard'}, seed=7)
        baseline = parameter_map(unscaled)
        expected = parameter_map(full)
        for module in full.modules():
            if isinstance(module, torch.nn.Linear):
                self.assertIsNone(module.bias)
        for name, parameter in expected.items():
            if name.endswith(('.proj.weight', '.fc2.weight')):
                torch.testing.assert_close(parameter, baseline[name] / math.sqrt(24), rtol=1e-6, atol=1e-9)
            else:
                self.assertTrue(torch.equal(parameter, baseline[name]), name)
        # Both workers own block zero, but execute different numbers of blocks.
        holders = [[0, 1]] + [[0]] * 4 + [[1]] * 7
        for rank in (0, 1):
            sub = make_model(cfg, worker=rank, num_workers=2, block_holders=holders, seed=7)
            for name, parameter in parameter_map(sub).items():
                self.assertTrue(torch.equal(parameter, expected[name]), name)

    def test_packed_swiglu_matches_separate_projections_and_gradients(self):
        model = make_model(model_config(n_layer=1, n_embd=24, n_head=3))
        block = model.blocks['0']
        x = torch.randn(2, 7, 24, requires_grad=True)
        y = x + block.attention(block.norm1(x), model.rope)
        gate, up = block.fc1.weight.chunk(2)
        z = block.norm2(y)
        expected = y + F.linear(F.silu(F.linear(z, gate)) * F.linear(z, up), block.fc2.weight)
        actual = block(x, model.rope)
        torch.testing.assert_close(actual, expected)
        inputs = (x, block.fc1.weight, block.fc2.weight)
        torch.testing.assert_close(torch.autograd.grad(actual.sum(), inputs),
                                   torch.autograd.grad(expected.sum(), inputs))

    def test_all_lm_options_match_manifest_and_cached_inference(self):
        tokens = torch.arange(16).reshape(2, 8)
        for position in ('rope', 'learned'):
            for norm in ('rmsnorm', 'layernorm'):
                for activation in ('swiglu', 'gelu'):
                    cfg = model_config(n_layer=3, n_embd=24, n_head=2, head_dim=8, block_size=8,
                                       position_encoding=position, norm=norm, activation=activation)
                    with self.subTest(position=position, norm=norm, activation=activation):
                        model = make_model(cfg).eval()
                        shapes = {n: list(p.shape) for n, p in parameter_map(model).items()}
                        self.assertEqual(shapes, manifest(cfg, 1)['shapes'])
                        cls = torch.nn.RMSNorm if norm == 'rmsnorm' else torch.nn.LayerNorm
                        for layer in (model.norm, model.blocks['0'].norm1, model.blocks['0'].norm2):
                            self.assertIsInstance(layer, cls)
                            self.assertEqual(layer.eps, cfg['layer_norm_eps'])
                        expected = model(tokens)
                        decode = CachedDecoder(model)
                        for end in range(3, 9):
                            out = decode(tokens[:, :end] if end == 3 else tokens[:, end-1:end])
                            self.assertFalse(out.requires_grad)
                            torch.testing.assert_close(out, expected[:, end-1])
                        with self.assertRaisesRegex(ValueError, 'block_size'):
                            decode(tokens[:, :1])
                        decode.reset()
                        torch.testing.assert_close(decode(tokens[:1, :1]), expected[:1, 0])
                        with self.assertRaisesRegex(ValueError, 'one new token'):
                            decode(tokens[:1, 1:3])
                        with self.assertRaisesRegex(ValueError, 'one new token'):
                            decode(tokens[:, 1:2])

    def test_meta_materialization_rebuilds_rotary_table_and_tied_head(self):
        cfg = model_config(n_layer=2, n_embd=24, n_head=3, block_size=12)
        with torch.device('meta'):
            full = Model(cfg)
        full.materialize('cpu')
        source = make_model(cfg)
        full.load_state_dict(source.state_dict())
        self.assertIs(full.head.weight, full.embedding.weight)
        self.assertTrue(torch.equal(full.rope, source.rope))
        tokens = torch.arange(12).reshape(1, 12)
        self.assertTrue(torch.equal(full(tokens), source(tokens)))

    def test_configuration_and_rng_are_not_mutated(self):
        config = model_config('lm', n_embd=24, n_head=3)
        before = dict(config)
        rng = torch.get_rng_state().clone()
        model = make_model(config, 1, .5, 8)
        self.assertEqual(config, before)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertIs(model.head.weight, model.embedding.weight)
        config['n_embd'] = 100
        self.assertEqual(model.config, before)

    def test_osp_clips_unique_averaged_gradient_before_adam(self):
        cfg = configuration('residual', 'O', seed=5)
        workers = [Worker(cfg, rank) for rank in range(4)]
        means = {}
        for name, holders in cfg['holders'].items():
            means[name] = torch.full_like(workers[holders[0]].params[name],
                                          sum(100.0 * (rank + 1) for rank in holders) / len(holders))
        norm = math.sqrt(sum(value.double().square().sum().item() for value in means.values()))
        self.assertGreater(norm, 1)
        factor = 1.0 / (norm + 1e-6)
        case = self
        for rank, worker in enumerate(workers):
            expected = original.make_model('residual', rank, .5, 5)
            opt = optimizer(expected, cfg['lr'])
            for name, parameter in parameter_map(expected).items():
                parameter.grad = means[name] * factor
            opt.step()
            for parameter in worker.params.values():
                parameter.grad = torch.full_like(parameter, 100.0 * (rank + 1))
            class KnownReduction:
                def mean(self, name, value, phase):
                    case.assertEqual(phase, 'GRAD')
                    return value.copy_(means[name])
                def clipping_factor(self, squares):
                    case.assertEqual(set(squares), {n for n, hs in cfg['holders'].items() if hs[0] == rank})
                    for name, square in squares.items():
                        case.assertEqual(square, means[name].double().square().sum().item())
                    return {'norm': norm, 'factor': factor}
            synchronize_round(worker, KnownReduction())
            for name, parameter in worker.params.items():
                self.assertTrue(torch.equal(parameter, parameter_map(expected)[name]), name)

    def test_custom_depth_width_context_and_irregular_assignment(self):
        holders = [[0, 1, 2], [2], [0, 1], [1, 2], [0]]
        for kind in ('lm', 'residual'):
            options = (dict(n_head=3, block_size=37) if kind == 'lm' else dict(input_dim=7, output_dim=5))
            config = model_config(kind, n_layer=5, n_embd=24, mlp_ratio=3, **options)
            declared = manifest(config, .5, 3, {'strategy': 'explicit', 'block_holders': holders})
            union = make_model(config, 0, 1, 7, num_workers=3)
            for rank in range(3):
                model = make_model(config, rank, .5, 7, num_workers=3, block_holders=holders)
                expected = {n: shape for n, shape in declared['shapes'].items() if rank in declared['holders'][n]}
                self.assertEqual({n: list(p.shape) for n, p in parameter_map(model).items()}, expected)
                self.assertEqual(list(model.blocks), [str(i) for i, ranks in enumerate(holders) if rank in ranks])
                for name, parameter in parameter_map(model).items():
                    self.assertTrue(torch.equal(parameter, parameter_map(union)[name]))
                x = torch.arange(74).reshape(2, 37) if kind == 'lm' else torch.ones(2, 7)
                logits = model(x)
                self.assertEqual(tuple(logits.shape), (2, 37, 256) if kind == 'lm' else (2, 5))
                logits.square().mean().backward()
                self.assertTrue(all(p.grad is not None for p in model.parameters()))
                if kind == 'lm':
                    with self.assertRaises(ValueError):
                        model(torch.zeros(2, 38, dtype=torch.long))

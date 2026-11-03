import unittest
import torch
from osp_training.models import make_model, parameter_map


class Models(unittest.TestCase):
    def test_owned_initialization_and_alias(self):
        full = make_model('lm', 0, 1, 17)
        full_p = parameter_map(full)
        self.assertIs(full.head.weight, full.embedding.weight)
        self.assertNotIn('head.weight', full_p)
        for i in range(4):
            sub = make_model('lm', i, .5, 17)
            self.assertEqual(len(sub.blocks), 4)
            self.assertEqual(sum(p.numel() for p in sub.parameters()), 842496)
            for name, p in parameter_map(sub).items():
                self.assertTrue(torch.equal(p, full_p[name]), name)
            self.assertIs(sub.head.weight, sub.embedding.weight)
            self.assertFalse(any('blocks.3.' in n or 'blocks.4.' in n for n in parameter_map(sub)) if i == 0 else False)

    def test_causal_and_all_blocks(self):
        model = make_model('lm', 0, 1, 1)
        self.assertEqual(list(model.blocks), ['0', '1', '2', '3', '4', '5'])
        x = torch.arange(16).reshape(1, 16)
        y = x.clone(); y[:, 8:] += 20
        with torch.no_grad():
            a, b = model(x), model(y)
        self.assertTrue(torch.equal(a[:, :8], b[:, :8]))
        self.assertEqual(tuple(a.shape), (1, 16, 256))

    def test_residual_shape(self):
        model = make_model('residual', 2, .5, 0)
        self.assertEqual(tuple(model(torch.zeros(16, 16)).shape), (16, 2))

    def test_initialization_preserves_caller_rng(self):
        before = torch.get_rng_state().clone()
        make_model('lm', 0, .5, 8)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

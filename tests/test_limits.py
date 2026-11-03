from fractions import Fraction as F
import unittest
from osp_diloco.manifest import Manifest, Tensor
from osp_diloco.protocol import Harness
from test_round import tiny, endpoints


class LimitTests(unittest.TestCase):
    def close(self, actual, expected):
        self.assertLessEqual(abs(actual - float(expected)), 1e-6 + 1e-5 * abs(float(expected)))

    def test_coverage_one_matches_independent_full_diloco_reference(self):
        m = Manifest((Tensor('a', (2,), (0, 1, 2, 3), 'one'), Tensor('b', (1,), (0, 1, 2, 3), 'one')))
        h = Harness(m)
        # Central exact test-only full-model oracle, no production update calls.
        x, momentum = [F(1)] * 3, [F(0)] * 3
        for r in range(4):
            local = [[x[k] - F((i + 1) * (k + 1) + r, 100) for k in range(3)] for i in range(4)]
            h.run_round({i: {'a': [float(v) for v in local[i][:2]], 'b': [float(local[i][2])]} for i in range(4)})
            for k in range(3):
                delta = x[k] - sum(local[i][k] for i in range(4)) / 4
                momentum[k] = F(9, 10) * momentum[k] + delta
                x[k] -= F(7, 10) * (delta + F(9, 10) * momentum[k])
            for w in h.workers.values():
                for actual, expected in zip(list(w.x['a']) + list(w.x['b']), x): self.close(actual, expected)
                for actual, expected in zip(list(w.b['a']) + list(w.b['b']), momentum): self.close(actual, expected)

    def test_h1_plain_sgd_holder_normalized_identity(self):
        h = Harness(tiny(H=1, eta=1, mu=0))
        lr = F(1, 8)
        supplied = {i: {name: [float(F(1) - lr * F((i + 1) * (k + 1), 3)) for k in range(len(x))]
                        for name, x in w.x.items()} for i, w in h.workers.items()}
        h.run_round(supplied)
        for t in h.manifest.tensors:
            for k in range(t.size):
                mean_gradient = sum(F((i + 1) * (k + 1), 3) for i in t.holders) / len(t.holders)
                self.close(h.workers[t.holders[0]].x[t.name][k], F(1) - lr * mean_gradient)

    def test_h1_adam_counterexample_unequal_gradients(self):
        # Bias-corrected first Adam step from zero moments is lr*g/(|g|+eps).
        # This is scalar algebra, not a native optimizer or model-training test.
        gradients, lr, eps = [1., -2.], 0.1, 1e-8
        local = [1 - lr * g / (abs(g) + eps) for g in gradients]
        mean_g = sum(gradients) / 2
        sync_adam = 1 - lr * mean_g / (abs(mean_g) + eps)
        for eta, mu in ((1., 0.), (0.7, 0.9)):
            h = Harness(Manifest((Tensor('x', (1,), (0, 1), 'one'),), H=1, eta=eta, mu=mu))
            h.run_round({0: {'x': [local[0]]}, 1: {'x': [local[1]]}, 2: {}, 3: {}})
            self.assertGreater(abs(h.workers[0].x['x'][0] - sync_adam), 0.09)

    def test_local_moment_sentinels_and_parameter_identity_survive_rounds(self):
        h = Harness(tiny())
        original = {}
        for i, w in h.workers.items():
            for name in w.w:
                for k in range(len(w.w[name])):
                    w.a[name][k], w.v[name][k] = i + k + .25, i + k + .5
            original[i] = ({name: values.tobytes() for name, values in w.a.items()},
                           {name: values.tobytes() for name, values in w.v.items()},
                           {name: id(values) for name, values in w.w.items()})
        for _ in range(3): h.run_round(endpoints(h))
        for i, w in h.workers.items():
            self.assertEqual(original[i], ({name: values.tobytes() for name, values in w.a.items()},
                                           {name: values.tobytes() for name, values in w.v.items()},
                                           {name: id(values) for name, values in w.w.items()}))
            self.assertEqual(w.step, 3 * h.manifest.H)

from fractions import Fraction as F
import unittest
from osp_diloco.manifest import Manifest, Tensor
from osp_diloco.protocol import Harness, ProtocolError


def tiny(**kwargs):
    return Manifest((Tensor('pair', (3,), (0, 2), 'one'),
                     Tensor('shared', (2,), (0, 1, 2, 3), 'one'),
                     Tensor('single', (1,), (3,), 'one')), chunk_bytes=8, **kwargs)


def endpoints(h, shift=0.1):
    return {i: {name: [v - shift * (i + 1) * (k + 1) for k, v in enumerate(values)]
                for name, values in w.x.items()} for i, w in h.workers.items()}


class RoundTests(unittest.TestCase):
    def assertClose(self, actual, expected):
        self.assertLessEqual(abs(actual - float(expected)), 1e-6 + 1e-5 * abs(float(expected)))

    def test_two_rounds_against_fraction_recurrence_and_owned_storage(self):
        h = Harness(tiny())
        expected_x = {t.name: [F(1)] * t.size for t in h.manifest.tensors}
        expected_b = {t.name: [F(0)] * t.size for t in h.manifest.tensors}
        for round_index in range(2):
            h.run_round(endpoints(h))
            for t in h.manifest.tensors:
                for k in range(t.size):
                    mean = sum(F(i + 1, 10) * (k + 1) for i in t.holders) / len(t.holders)
                    b = F(9, 10) * expected_b[t.name][k] + mean
                    x = expected_x[t.name][k] - F(7, 10) * (mean + F(9, 10) * b)
                    expected_b[t.name][k], expected_x[t.name][k] = b, x
                    for i in t.holders:
                        self.assertClose(h.workers[i].x[t.name][k], x)
                        self.assertClose(h.workers[i].b[t.name][k], b)
                        self.assertLess(h.workers[i].x[t.name][k], 1)
            self.assertEqual(h.round, round_index + 1)
            for i, w in h.workers.items():
                self.assertEqual(set(w.w), {t.name for t in h.manifest.owned(i)})
                for name in w.w:
                    self.assertIsNot(w.x[name], w.w[name])
                    self.assertEqual(w.x[name], w.w[name])
                self.assertEqual(w.step, (round_index + 1) * h.manifest.H)

    def test_no_momentum_averages_endpoints_and_singleton_outer_is_active(self):
        h = Harness(tiny(eta=1, mu=0))
        supplied = endpoints(h)
        h.run_round(supplied)
        for t in h.manifest.tensors:
            for k in range(t.size):
                expected = sum(supplied[i][t.name][k] for i in t.holders) / len(t.holders)
                self.assertClose(h.workers[t.holders[0]].x[t.name][k], expected)
        h = Harness(tiny())
        supplied = endpoints(h)
        h.run_round(supplied)
        self.assertNotEqual(h.workers[3].x['single'][0], supplied[3]['single'][0])

    def test_reject_nonfinite_mismatched_or_unowned_endpoints(self):
        for change in ('nonfinite', 'shape', 'unowned', 'missing'):
            h = Harness(tiny())
            supplied = endpoints(h)
            if change == 'nonfinite': supplied[0]['pair'][0] = float('nan')
            elif change == 'shape': supplied[0]['pair'].pop()
            elif change == 'unowned': supplied[0]['single'] = [1]
            else: supplied.pop(1)
            with self.subTest(change=change), self.assertRaises(ProtocolError):
                h.run_round(supplied)
            self.assertEqual(h.phase, 'ABORTED')
            self.assertEqual(h.round, 0)

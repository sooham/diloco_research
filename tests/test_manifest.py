import unittest
from osp_diloco.manifest import Manifest, Tensor, cyclic_holders, initialize


class ManifestTests(unittest.TestCase):
    def test_exact_masks_counts_aliases_and_order_independent_initialization(self):
        for coverage, count in [(0.5, 2), (0.75, 3), (1, 4)]:
            tensors = [Tensor('embed.weight', (3,), (0, 1, 2, 3))]
            tensors += [Tensor(f'block.{b}.weight', (2,), cyclic_holders(b, coverage)) for b in range(6)]
            m = Manifest(tuple(sorted(tensors, key=lambda t: t.name)), (('head.weight', 'embed.weight'),))
            for worker in range(4):
                interior = [t for t in m.owned(worker) if t.name.startswith('block.') and t.name.split('.')[1] in '1234']
                self.assertEqual(len(interior), count)
                forward = {t.name: initialize(m.seed, t) for t in m.owned(worker)}
                reverse = {t.name: initialize(m.seed, t) for t in reversed(m.owned(worker))}
                self.assertEqual(forward, reverse)
                self.assertNotIn('head.weight', forward)
            self.assertEqual(m.counts()['P'], 15)
            self.assertEqual(m.counts()['P_shared'], 7 if coverage < 1 else 15)
            for b in range(1, 5):
                self.assertEqual(len(cyclic_holders(b, coverage)), count)
        self.assertEqual([cyclic_holders(b, .5) for b in range(1, 5)], [(0, 3), (0, 1), (1, 2), (2, 3)])
        self.assertEqual([cyclic_holders(b, .75) for b in range(1, 5)], [(0, 2, 3), (0, 1, 3), (0, 1, 2), (1, 2, 3)])

    def test_invalid_ownership_shapes_names_aliases_and_chunk_budget(self):
        invalid = [
            (Tensor('x', (1,), ()),), (Tensor('x', (0,), (0,)),),
            (Tensor('x', (1,), (0, 0)),), (Tensor('x', (1,), (4,)),),
            (Tensor('x', (1,), (0,)), Tensor('x', (1,), (1,))),
        ]
        for tensors in invalid:
            with self.subTest(tensors=tensors), self.assertRaises(ValueError):
                Manifest(tensors)
        for aliases in [(('x', 'x'),), (('head', 'missing'),)]:
            with self.assertRaises(ValueError):
                Manifest((Tensor('x', (1,), (0,)),), aliases)
        with self.assertRaises(ValueError):
            Manifest((Tensor('x', (1,), (0,)),), chunk_bytes=1048580)

    def test_initializer_roles_and_manifest_roundtrip(self):
        specs = (Tensor('n.bias', (2,), (0,), 'zero'), Tensor('n.scale', (2,), (0,), 'one'))
        m = Manifest(specs)
        self.assertEqual(list(initialize(0, specs[0])), [0, 0])
        self.assertEqual(list(initialize(0, specs[1])), [1, 1])
        self.assertEqual(Manifest.from_dict(m.to_dict()), m)
        self.assertEqual(Manifest.from_dict(m.to_dict()).hash, m.hash)

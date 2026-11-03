import math
import tempfile
import unittest
from pathlib import Path
import torch
from torch.nn import functional as F
from osp_training.models import make_model, parameter_map
from osp_training.engine import Training, optimizer, schedule


def batches(step=0):
    g = torch.Generator().manual_seed(313 + step)
    xs = [torch.randn(4, 16, generator=g) for _ in range(4)]
    return [(x, (x[:, 0] > 0).long()) for x in xs]


class Engine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.use_deterministic_algorithms(True)

    def test_reference_mean_microbatches(self):
        train = Training('residual', 'R', seed=9, lr=.001)
        ref = make_model('residual', 0, 1, 9)
        opt = optimizer(ref, .001)
        for step in range(3):
            bs = batches(step)
            opt.zero_grad(set_to_none=True)
            for x, y in bs:
                (F.cross_entropy(ref(x), y) / 4).backward()
            torch.nn.utils.clip_grad_norm_(ref.parameters(), 1, foreach=False)
            for group in opt.param_groups:
                group['lr'] = schedule(.001, step)
            opt.step()
            train.advance(bs)
            for n, p in parameter_map(ref).items():
                torch.testing.assert_close(train.workers[0].params[n], p, atol=1e-6, rtol=1e-5)

    def test_osp_unique_global_clip_and_holder_mean(self):
        train = Training('residual', 'O', seed=2, lr=.001)
        # Independent unequal-holder gradient oracle, deliberately heavily clipped.
        gradients = []
        for i, worker in enumerate(train.workers):
            gradients.append({n: torch.full_like(p, float(i + 1)) for n, p in worker.params.items()})
            for n, p in worker.params.items():
                p.grad = gradients[-1][n].clone()
        expected = {n: sum(gradients[i][n] for i in owners) / len(owners)
                    for n, owners in train.holders.items()}
        norm = math.sqrt(sum(g.double().square().sum().item() for g in expected.values()))
        got = train.reduce_gradients()
        self.assertAlmostEqual(got, norm)
        for worker in train.workers:
            for n, p in worker.params.items():
                torch.testing.assert_close(p.grad, expected[n] / (norm + 1e-6), atol=1e-7, rtol=1e-6)
        train = Training('residual', 'O', seed=2, lr=.001)
        train.advance(batches())
        train.validate_boundary()
        for n, owners in train.holders.items():
            states = [train.workers[i].opt.state[train.workers[i].params[n]] for i in owners]
            for s in states[1:]:
                for k in ('step', 'exp_avg', 'exp_avg_sq'):
                    self.assertTrue(torch.equal(s[k], states[0][k]))

    def test_diloco_native_optimizer_oracle_and_identity(self):
        train = Training('residual', 'D8', seed=3, lr=.001)
        refs = [make_model('residual', i, 1, 3) for i in range(4)]
        opts = [optimizer(m, .001) for m in refs]
        committed = {n: p.detach().clone() for n, p in parameter_map(refs[0]).items()}
        momentum = {n: torch.zeros_like(p) for n, p in committed.items()}
        identities = [[id(p) for p in w.params.values()] for w in train.workers]
        for step in range(16):
            bs = batches(step)
            for model, opt, (x, y) in zip(refs, opts, bs):
                opt.zero_grad(set_to_none=True)
                F.cross_entropy(model(x), y).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1, foreach=False)
                for group in opt.param_groups:
                    group['lr'] = schedule(.001, step)
                opt.step()
            train.advance(bs)
            if (step + 1) % 8 == 0:
                with torch.no_grad():
                    for name, old in committed.items():
                        delta = sum((old - parameter_map(m)[name]).double() for m in refs) / 4
                        # Independent double arithmetic is compared with specified FP32 tolerance.
                        next_b = .9 * momentum[name].double() + delta
                        new = old.double() - .7 * (delta + .9 * next_b)
                        momentum[name].copy_(next_b); old.copy_(new)
                        for m in refs:
                            parameter_map(m)[name].copy_(old)
                        torch.testing.assert_close(train.workers[0].x[name], old, atol=1e-6, rtol=1e-5)
                train.validate_boundary()
        for i, w in enumerate(train.workers):
            self.assertEqual([id(p) for p in w.params.values()], identities[i])
            for n, p in w.params.items():
                self.assertEqual(w.opt.state[p]['step'].item(), 16)
                self.assertNotEqual(p.data_ptr(), w.x[n].data_ptr())
                for key in ('exp_avg', 'exp_avg_sq'):
                    torch.testing.assert_close(w.opt.state[p][key], opts[i].state[parameter_map(refs[i])[n]][key], atol=1e-6, rtol=1e-5)

    def test_checkpoint_resume_and_reject_incomplete(self):
        for arm in ('R', 'O', 'D8'):
            train = Training('residual', arm, seed=1, lr=.001)
            for step in range(8): train.advance(batches(step))
            with tempfile.TemporaryDirectory() as d:
                path = Path(d) / 'complete'
                train.save(path, {'dataset_hash': 'test-fixture', 'elapsed': 3.0})
                resumed, extra = Training.load(path)
                self.assertEqual(extra['elapsed'], 3.0)
                for step in range(8, 16):
                    train.advance(batches(step)); resumed.advance(batches(step))
                self.assertEqual(train.state_hash(), resumed.state_hash())
                self.assertEqual(train.inventory(), resumed.inventory())
                (path / 'worker-2.pt').unlink()
                with self.assertRaises(ValueError): Training.load(path)
        train = Training('residual', 'D8')
        train.advance(batches())
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError): train.save(Path(d) / 'partial', {})

    def test_assembly_uses_committed_complete_six_blocks(self):
        train = Training('residual', 'O')
        train.advance(batches())
        full = train.assemble()
        self.assertEqual(len(full.blocks), 6)
        for n, p in parameter_map(full).items():
            self.assertTrue(torch.equal(p, train.workers[train.holders[n][0]].params[n]))
        with torch.no_grad(): train.workers[1].params['stem.weight'].add_(1)
        with self.assertRaises(ValueError): train.assemble()

    def test_real_stream_resume_and_lm_alias_state(self):
        from osp_training.data import Stream
        train = Training('residual', 'D8', seed=4)
        stream = Stream('residual', 4)
        for _ in range(8): train.advance(stream.next())
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'cp'
            train.save(path, {'data': stream.state()})
            resumed, extra = Training.load(path)
            other = Stream('residual', 4); other.restore(extra['data'])
            for _ in range(8):
                train.advance(stream.next()); resumed.advance(other.next())
            self.assertEqual(train.state_hash(), resumed.state_hash())
            self.assertEqual(stream.state(), other.state())
        for arm in ('R', 'O'):
            lm = Training('lm', arm)
            g = torch.Generator().manual_seed(42)
            lm.advance([(torch.randint(256, (2, 8), generator=g), torch.randint(256, (2, 8), generator=g)) for _ in range(4)])
            for w in lm.workers:
                self.assertIs(w.model.embedding.weight, w.model.head.weight)
                self.assertEqual(len(w.opt.state), len(w.params))
                self.assertEqual(len({id(p) for group in w.opt.param_groups for p in group['params']}), len(w.params))
                self.assertEqual(set(w.opt.state), set(w.params.values()))
                self.assertNotIn('head.weight', w.params)
            lm.validate_boundary()

    def test_checkpoint_rejects_malformed_state_and_optimizer(self):
        import hashlib
        import json
        from osp_training.engine import canonical
        train = Training('residual', 'O')
        train.advance(batches())
        for change in ('shape', 'dtype', 'hyperparameters', 'missing_state', 'duplicate_parameter'):
            with tempfile.TemporaryDirectory() as d:
                path = Path(d) / 'cp'; train.save(path, {})
                file = path / 'worker-0.pt'
                state = torch.load(file, weights_only=True)
                name = next(iter(state['parameters']))
                if change == 'shape': state['parameters'][name] = torch.ones(1)
                elif change == 'dtype': state['parameters'][name] = state['parameters'][name].double()
                elif change == 'hyperparameters': state['optimizer']['param_groups'][0]['betas'] = (.5, .5)
                elif change == 'missing_state': state['optimizer']['state'].pop(next(iter(state['optimizer']['state'])))
                else: state['optimizer']['param_groups'][0]['params'][1] = state['optimizer']['param_groups'][0]['params'][0]
                torch.save(state, file)
                record = json.loads((path / 'complete.json').read_bytes())
                record['files'][file.name] = hashlib.sha256(file.read_bytes()).hexdigest()
                (path / 'complete.json').write_bytes(canonical(record))
                with self.assertRaises(ValueError, msg=change): Training.load(path)

    def test_lm_checkpoint_keeps_tie_and_native_optimizer_association(self):
        def byte_batches(step):
            g = torch.Generator().manual_seed(810 + step)
            return [(torch.randint(256, (2, 8), generator=g), torch.randint(256, (2, 8), generator=g)) for _ in range(4)]
        train = Training('lm', 'O', seed=5)
        train.advance(byte_batches(0))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'lm'
            train.save(path, {'data_cursor': 1})
            resumed, _ = Training.load(path)
            for w in resumed.workers:
                self.assertIs(w.model.embedding.weight, w.model.head.weight)
                self.assertEqual(set(w.opt.state), set(w.params.values()))
            train.advance(byte_batches(1)); resumed.advance(byte_batches(1))
            self.assertEqual(train.state_hash(), resumed.state_hash())

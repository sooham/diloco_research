import tempfile
import unittest
from pathlib import Path
import torch
from osp_training.engine import Training, optimizer, schedule
from osp_training.models import make_model, parameter_map
from test_engine import batches


class Combination(unittest.TestCase):
    def test_owned_local_adam_outer_and_resume(self):
        for arm, interval, eta, mu in [('C1', 1, .7, .9), ('C8', 8, .7, .9), ('A32', 32, 1., 0.)]:
            train = Training('residual', arm, seed=4)
            models = [make_model('residual', i, .5, 4) for i in range(4)]
            opts = [optimizer(m, .001) for m in models]
            old = {n: train.workers[hs[0]].params[n].detach().double().clone() for n, hs in train.holders.items()}
            momentum = {n: torch.zeros_like(p) for n, p in old.items()}
            ids = [[id(p) for p in w.params.values()] for w in train.workers]
            for step in range(2 * interval):
                bs = batches(step)
                for model, opt, (x, y) in zip(models, opts, bs):
                    opt.zero_grad(set_to_none=True)
                    torch.nn.functional.cross_entropy(model(x), y).backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1, foreach=False)
                    for group in opt.param_groups: group['lr'] = schedule(.001, step)
                    opt.step()
                train.advance(bs)
                if (step + 1) % interval == 0:
                    with torch.no_grad():
                        for n, hs in train.holders.items():
                            delta = sum(old[n] - parameter_map(models[i])[n].double() for i in hs) / len(hs)
                            momentum[n] = mu * momentum[n] + delta
                            old[n] = old[n] - eta * (delta + mu * momentum[n])
                            for i in hs:
                                parameter_map(models[i])[n].copy_(old[n])
                                torch.testing.assert_close(train.workers[i].x[n], old[n].float(), atol=1e-6, rtol=1e-5)
                    train.validate_boundary()
            for i, w in enumerate(train.workers):
                self.assertEqual(ids[i], [id(p) for p in w.params.values()])
                self.assertEqual(set(w.x), set(w.params))
                self.assertLess(len(w.model.blocks), 6)
                for n, p in w.params.items():
                    self.assertNotEqual(p.data_ptr(), w.x[n].data_ptr())
                    for key in ('step', 'exp_avg', 'exp_avg_sq'):
                        torch.testing.assert_close(w.opt.state[p][key], opts[i].state[parameter_map(models[i])[n]][key], atol=1e-6, rtol=1e-5)
            with tempfile.TemporaryDirectory() as d:
                train.save(Path(d) / 'cp', {})
                loaded, _ = Training.load(Path(d) / 'cp')
                self.assertEqual(train.state_hash(), loaded.state_hash())

    def test_coverage_one_exact_diloco_and_c1_not_osp(self):
        combined = Training('residual', 'C8', coverage=1)
        baseline = Training('residual', 'D8')
        for step in range(16):
            combined.advance(batches(step)); baseline.advance(batches(step))
        self.assertEqual(combined.state_hash(), baseline.state_hash())
        combined, osp = Training('residual', 'C1'), Training('residual', 'O')
        combined.advance(batches()); osp.advance(batches())
        self.assertFalse(torch.equal(combined.workers[0].params['stem.weight'], osp.workers[0].params['stem.weight']))

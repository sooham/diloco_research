"""Bounded correctness fixtures, never research training attempts."""
import tempfile
import json
import os
import time
import unittest
from pathlib import Path
import torch
from osp_training.engine import Training
from osp_training.data import Stream
from osp_training.models import make_model as reference_model, parameter_map
from osp_gpu.models import make_model
from osp_gpu.runtime import ProcessTraining, configuration, setup


class Models(unittest.TestCase):
    def test_tiny_is_exact_original_and_small_owns_only_its_blocks(self):
        a = parameter_map(reference_model('lm', 1, .5, 7))
        b = parameter_map(make_model('lm', 1, .5, 7))
        self.assertEqual(set(a), set(b))
        for n in a: self.assertTrue(torch.equal(a[n], b[n]), n)
        cfg = configuration('lm', 'C32', 7, .001, model_size='small')
        self.assertGreater(cfg['P'], 18_000_000)
        self.assertLess(cfg['P'], 20_000_000)
        for i in range(4):
            with torch.device('meta'):
                from osp_gpu.models import Model
                model = Model('lm', i, .5, 'small')
            self.assertEqual(set(parameter_map(model)), {n for n,h in cfg['holders'].items() if i in h})
            self.assertIs(model.embedding.weight, model.head.weight)


class Runtime(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable locally; Stage A remains mandatory')
    def test_cuda_tie_native_adam_devices_and_checkpoint(self):
        os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/'gpu-checkpoint'
            args=dict(kind='lm',arm='C1',data_root=Path(__file__).resolve().parents[1]/'.phase4/data',
                      devices=['cuda:0']*4,concurrent=False)
            with ProcessTraining(**args) as train:
                train.advance();train.save(path,{})
                expected=train.state_hash()
            with ProcessTraining(**args,checkpoint=path) as resumed:
                # Runtime validation asserts tie identity, CPU Adam step counters,
                # GPU moments, all owned tensors and exact released state.
                self.assertEqual(expected,resumed.state_hash())

    def test_cpu_reference_owned_state_and_restart(self):
        setup('cpu')
        reference = Training('residual', 'C1', 7, .001)
        stream = Stream('residual', 7)
        for _ in range(2): reference.advance(stream.next())
        with tempfile.TemporaryDirectory() as root:
            checkpoint = Path(root)/'checkpoint'
            with ProcessTraining('residual', 'C1', 7, .001) as actual:
                actual.advance(); actual.save(checkpoint, {})
                actual.advance()
                self.assertEqual(reference.state_hash(), actual.state_hash())
                inspected = actual.inspect()
                self.assertTrue(all(v['inventory']['adam'] > 0 for k,v in inspected.items() if k.startswith('worker')))
            with ProcessTraining('residual', 'C1', 7, .001, checkpoint=checkpoint) as resumed:
                resumed.advance()
                self.assertEqual(reference.state_hash(), resumed.state_hash())

    def test_full_coverage_combination_matches_diloco(self):
        setup('cpu')
        reference = Training('residual', 'D8', 7, .001)
        stream = Stream('residual', 7)
        for _ in range(8): reference.advance(stream.next())
        with ProcessTraining('residual', 'C8', 7, .001, coverage=1) as actual:
            actual.advance()
            self.assertEqual(reference.state_hash(), actual.state_hash())

    def test_killed_worker_fails_without_hanging(self):
        with ProcessTraining('residual', 'C1', timeout=10) as train:
            for sock in train.endpoint.peers.values(): sock.settimeout(1)
            train.processes[0].kill(); train.processes[0].join()
            start = time.monotonic()
            with self.assertRaises((EOFError, OSError, TimeoutError)):
                train.advance()
            self.assertLess(time.monotonic()-start, 4)

    def test_checkpoint_config_and_source_mismatch_are_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            checkpoint = Path(root)/'checkpoint'
            with ProcessTraining('residual', 'C1') as train:
                train.advance(); train.save(checkpoint, {})
            with self.assertRaisesRegex(ValueError, 'incompatible checkpoint'):
                ProcessTraining('residual', 'C1', seed=2, checkpoint=checkpoint)
            path=checkpoint/'complete.json'; record=json.loads(path.read_text())
            record['config']['runtime_source']['sources']['osp_gpu/runtime.py']='0'*64
            path.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, 'incompatible checkpoint'):
                ProcessTraining('residual', 'C1', checkpoint=checkpoint)


if __name__ == '__main__': unittest.main()

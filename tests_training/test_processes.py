import tempfile
import unittest
from pathlib import Path
import torch
from osp_training.data import Stream
from osp_training.engine import Training
from osp_training.processes import ProcessTraining, configuration, WORKERS


class Processes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2); torch.use_deterministic_algorithms(True)

    def test_direct_ipc_exact_reference_all_algorithms(self):
        for arm in ('R', 'O', 'C1', 'C8', 'D8', 'A32', 'C32', 'D32'):
            with self.subTest(arm=arm):
                reference = Training('residual', arm, seed=7)
                stream = Stream('residual', 7)
                with ProcessTraining('residual', arm, seed=7, timeout=15, concurrent=arm in ('C32', 'D32')) as actual:
                    rounds = 2 if arm in ('C32', 'D32') else 1
                    for _ in range(rounds): actual.advance()
                    for _ in range(actual.cfg['H']*rounds): reference.advance(stream.next())
                    inspection = actual.inspect()
                    self.assertEqual(actual.state_hash(inspection), reference.state_hash())
                    payload = sum(inspection[p]['stats']['payload_by_category'].get('training_tensor', 0) for p in WORKERS)
                    self.assertEqual(payload, actual.cfg['training_payload_bytes_per_round']*rounds)
                    self.assertEqual(actual.release, reference.release)

    def test_snapshot_and_complete_native_checkpoint_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / 'cp'
            with ProcessTraining('residual', 'C8', seed=3, timeout=15) as first:
                first.advance()
                evaluated = first.evaluate('validation')
                self.assertEqual(evaluated['target_count'], 1024)
                repeated = first.evaluate('validation')
                self.assertEqual(repeated['loss'], evaluated['loss'])
                first.save(checkpoint, {'cursor': 8})
                first.advance(); expected = first.state_hash()
            with ProcessTraining('residual', 'C8', seed=3, timeout=15, checkpoint=checkpoint) as resumed:
                self.assertEqual(resumed.step, 8)
                resumed.advance()
                self.assertEqual(resumed.state_hash(), expected)
            (checkpoint / 'worker-1.pt').unlink()
            with self.assertRaises((ValueError, OSError)):
                ProcessTraining('residual', 'C8', seed=3, checkpoint=checkpoint)

    def test_payload_oracle_and_no_coordinator_model(self):
        full, masked = configuration('lm', 'D32', 1, .001), configuration('lm', 'C32', 1, .001)
        self.assertEqual(full['P'], 1239040)
        self.assertEqual(masked['P_shared'], 445952)
        self.assertEqual(full['training_payload_bytes_per_round'], 29736960)
        self.assertEqual(masked['training_payload_bytes_per_round'], 17047552)
        self.assertEqual(configuration('lm', 'C32', 1, .001, .75)['training_payload_bytes_per_round'], 23392256)

    def test_worker_loss_cannot_publish_partial_round(self):
        with ProcessTraining('residual', 'C8', timeout=2) as train:
            released = dict(train.release)
            train.processes[2].terminate(); train.processes[2].join()
            with self.assertRaises((OSError, EOFError, TimeoutError)): train.advance()
            self.assertEqual(train.release, released)
            self.assertEqual(train.round, 0)
            with self.assertRaises(ValueError): train.evaluate('validation')

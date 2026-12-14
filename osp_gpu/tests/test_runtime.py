"""Opt-in bounded synthetic tests; no research corpus or study ledger is used."""
import os
from pathlib import Path
import tempfile
import unittest
from osp_gpu.config import configuration
from osp_gpu.device import setup
from osp_gpu.runtime import ProcessTraining
from osp_gpu.tests.reference import Reference


@unittest.skipUnless(os.environ.get('OSP_RUN_MODEL_TESTS') == '1', 'model execution requires explicit opt-in')
class Runtime(unittest.TestCase):
    def test_all_families_match_independent_sequential_reference(self):
        setup('cpu')
        for arm in ('R', 'O', 'D3', 'C1', 'C3', 'A3'):
            with self.subTest(arm=arm):
                reference = Reference(configuration('residual', arm, seed=7))
                with ProcessTraining('residual', arm, seed=7) as actual:
                    for _ in range(2):
                        reference.advance()
                        actual.advance()
                    self.assertEqual(actual.state_hash(), reference.state_hash())
                    inspection = actual.inspect()
                    payload = sum(inspection[f'worker-{i}']['stats']['payload_by_category'].get('training_tensor', 0) for i in range(4))
                    self.assertEqual(payload, 2 * actual.cfg['socket_training_payload_bytes_per_round'])

    def test_full_coverage_equivalences_and_c1_distinction(self):
        for first, second in (('O', 'R'), ('C3', 'D3')):
            with ProcessTraining('residual', first, coverage=1) as a:
                a.advance()
                expected = a.state_hash()
            with ProcessTraining('residual', second, coverage=1) as b:
                b.advance()
                self.assertEqual(expected, b.state_hash())
        with ProcessTraining('residual', 'O') as a:
            a.advance()
            osp = {n: v['w'] for n, v in a.inspect(include_state=True)['worker-0']['state_hash'].items()}
        with ProcessTraining('residual', 'C1') as b:
            b.advance()
            combined = {n: v['w'] for n, v in b.inspect(include_state=True)['worker-0']['state_hash'].items()}
            self.assertNotEqual(osp, combined)

    def test_checkpoint_continuation_and_source_rejection_all_families(self):
        for arm in ('R', 'O', 'D3', 'C3', 'A3'):
            with self.subTest(arm=arm), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'checkpoint'
                with ProcessTraining('residual', arm) as train:
                    train.advance()
                    train.save(path, {})
                    train.advance()
                    expected = train.state_hash()
                with ProcessTraining('residual', arm, checkpoint=path) as resumed:
                    resumed.advance()
                    self.assertEqual(expected, resumed.state_hash())
                    self.assertEqual(resumed.evaluate('validation')['target_count'], 1024)
                with self.assertRaises(ValueError):
                    ProcessTraining('residual', arm, seed=99, checkpoint=path)

    def test_worker_failure_blocks_checkpoint_and_evaluation(self):
        # Fresh Python/Torch processes can take more than two seconds to start.
        # The short deadline belongs to the deliberate failure, not startup.
        train = ProcessTraining('residual', 'C3', timeout=120)
        try:
            for peer in train.endpoint.peers.values():
                peer.settimeout(2)
            train.processes[1].kill()
            train.processes[1].join()
            with self.assertRaises((OSError, EOFError, TimeoutError)):
                train.advance()
            with self.assertRaises(ValueError):
                train.evaluate('validation')
        finally:
            train.close(abort=True)

    def test_variable_worker_counts_match_reference_and_resume(self):
        setup('cpu')
        for workers in (1, 2, 3, 5):
            for arm in ('R', 'O', 'D2', 'C2', 'A2'):
                with self.subTest(workers=workers, arm=arm), tempfile.TemporaryDirectory() as directory:
                    assignment = ({'strategy': 'full'} if arm.startswith(('R', 'D')) else
                                  {'strategy': 'cyclic', 'shared_blocks': [0], 'replicas': max(1, workers - 1)})
                    options = dict(kind='residual', arm=arm, workers=workers, assignment=assignment,
                        model={'n_layer': 3, 'n_embd': 12, 'input_dim': 7, 'output_dim': 3},
                        batch_size=3, evaluation_batch_size=5,
                        dataset={'source': 'synthetic', 'train_examples': 90, 'validation_examples': 17})
                    reference = Reference(configuration(**options))
                    checkpoint = Path(directory) / 'checkpoint'
                    with ProcessTraining(**options) as train:
                        train.advance()
                        reference.advance()
                        self.assertEqual(train.state_hash(), reference.state_hash())
                        train.save(checkpoint, {})
                        train.advance()
                        expected = train.state_hash()
                        self.assertEqual(train.evaluate('validation')['target_count'], 17)
                    with ProcessTraining(**options, checkpoint=checkpoint) as resumed:
                        resumed.advance()
                        self.assertEqual(resumed.state_hash(), expected)

    def test_irregular_assignment_and_local_lm_context_restart(self):
        from osp_gpu.corpus import prepare
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for split in ('train', 'monitor'):
                (root / (split + '.txt')).write_text((split + ' abcdefghijklmnopqrstuvwxyz\n') * 100)
            dataset = {'source': 'local', 'format': 'text', 'splits': {
                split: {'files': [str(root / (split + '.txt'))]} for split in ('train', 'monitor')}}
            prepare(root / 'data', dataset)
            options = dict(kind='lm', arm='C2', workers=3, dataset=dataset, data_root=root / 'data',
                model={'n_layer': 3, 'n_embd': 12, 'n_head': 3, 'block_size': 17}, batch_size=1,
                evaluation_segments=5, evaluation_batch_size=2,
                assignment={'strategy': 'explicit', 'block_holders': [[0, 2], [1], [1, 2]]})
            with ProcessTraining(**options) as train:
                train.advance()
                train.save(root / 'checkpoint', {})
                train.advance()
                expected = train.state_hash()
                self.assertEqual(train.evaluate('monitor')['target_count'], 85)
            with ProcessTraining(**options, checkpoint=root / 'checkpoint') as resumed:
                resumed.advance()
                self.assertEqual(resumed.state_hash(), expected)

    def test_custom_optimizer_schedule_and_outer_settings_resume(self):
        setup('cpu')
        for arm in ('R', 'O', 'D2', 'C2', 'A2'):
            with self.subTest(arm=arm), tempfile.TemporaryDirectory() as directory:
                options = dict(kind='residual', arm=arm, workers=2, batch_size=3,
                    model={'n_layer': 3, 'n_embd': 12},
                    optimizer={'betas': [.8, .97], 'eps': 1e-6, 'weight_decay': .2, 'vector_weight_decay': .03},
                    lr=.004, lr_schedule={'type': 'linear', 'warmup_steps': 0, 'decay_steps': 12, 'min_lr_ratio': .25},
                    grad_clip_norm=.25)
                if arm[0] in 'DC':
                    options['outer_optimizer'] = {'lr': .4, 'momentum': .8}
                reference = Reference(configuration(**options))
                checkpoint = Path(directory) / 'checkpoint'
                with ProcessTraining(**options) as train:
                    train.advance()
                    reference.advance()
                    self.assertEqual(train.state_hash(), reference.state_hash())
                    train.save(checkpoint, {})
                    train.advance()
                    reference.advance()
                    expected = reference.state_hash()
                    self.assertEqual(train.state_hash(), expected)
                with ProcessTraining(**options, checkpoint=checkpoint) as resumed:
                    resumed.advance()
                    self.assertEqual(resumed.state_hash(), expected)
                with self.assertRaises(ValueError):
                    ProcessTraining(**{**options, 'lr_schedule': {'type': 'constant'}}, checkpoint=checkpoint)

"""Holdout selection/failure checks and opt-in tiny full-model evaluations."""
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from osp_gpu.corpus import prepare
from osp_gpu.final_evaluation import select, launch, check_selection, run_child
from osp_gpu.run import resolve, launch as train_launch
from osp_gpu.utils import canonical, file_hash, write


def fixture(root, arm='C2', cuda=False):
    # Equal contents in distinct fixture files let holdout match the final
    # monitor loss exactly. Real study splits must not deliberately duplicate data.
    for split in ('train', 'monitor', 'holdout'):
        (root / (split + '.txt')).write_text('A tiny deterministic fixture for full-model evaluation.\n' * 100)
    dataset = {'source': 'local', 'format': 'text', 'cache_layout': 'sharded', 'splits': {
        split: {'files': [str(root / (split + '.txt'))]} for split in ('train', 'monitor', 'holdout')}}
    manifest, _ = prepare(root / 'data', dataset, min_free_bytes=0)
    execution = {'devices': ['cpu', 'cpu'], 'transport': 'socket', 'evaluation_segments': 3, 'evaluation_batch_size': 2}
    if cuda:
        execution.update(devices=['cuda:0', 'cuda:1'], transport='nccl', precision='bfloat16',
                         attention_backend='flash', gradient_backend='ddp' if arm == 'R' else 'manual')
    spec = {'model': {'kind': 'lm', 'n_layer': 3, 'n_embd': 24, 'n_head': 3, 'block_size': 16},
        'experiment': {'arm': arm, 'workers': 2}, 'training': {'batch_size': 2, 'microbatch_size': 1},
        'execution': execution, 'dataset': dataset, 'data_root': str(root / 'data'),
        'run': {'steps': 2, 'evaluation_interval': 2, 'seconds': 60, 'rss_bytes': 8 * 2**30}}
    protocol = root / 'protocol.md'
    protocol.write_text('Fixture: select the fixed two-update endpoint; three holdout segments, once.\n')
    return spec, manifest, protocol


def metadata_run(root):
    """A stub checkpoint for metadata tests; no tensors or model execution."""
    spec, manifest, protocol = fixture(root)
    spec, cfg, _ = resolve(spec)
    cfg['data_hash'] = manifest['hash']
    output = root / 'run'
    checkpoint = output / 'checkpoint-2'
    checkpoint.mkdir(parents=True)
    files = {}
    for rank in range(2):
        path = checkpoint / f'worker-{rank}.pt'
        path.write_bytes(b'metadata fixture only; not a tensor checkpoint')
        files[path.name] = {'hash': file_hash(path), 'bytes': path.stat().st_size}
    write(checkpoint / 'complete.json', {'format': 4, 'config': cfg, 'step': 2, 'round': 1,
                                        'snapshot_count': 2, 'files': files, 'state_hash': 'fixture'})
    binding = sha256(canonical({'spec': spec, 'config': cfg})).hexdigest()
    report = {'status': 'complete', 'config': cfg, 'binding': binding, 'steps': 2, 'round': 1,
              'checkpoint': checkpoint.name, 'checkpoint_manifest_hash': file_hash(checkpoint / 'complete.json'),
              'quality_target_attained': False}
    write(output / 'run.json', spec)
    write(output / 'report.json', report)
    write(output / 'ledger.json', {'format': 4, 'spec': spec, 'status': 'complete', 'binding': binding,
                                   'report_hash': file_hash(output / 'report.json')})
    return output, protocol


class Selection(unittest.TestCase):
    def test_selection_is_metadata_only_and_cannot_be_replaced(self):
        with tempfile.TemporaryDirectory() as folder:
            root, protocol = metadata_run(Path(folder))
            with patch('osp_gpu.final_evaluation.ProcessTraining', side_effect=AssertionError('executed a model')):
                selection = select(root, protocol, 60, 8 * 2**30)
                self.assertEqual(check_selection(root)[0], selection)
            self.assertEqual(selection['identity']['target_count'], 48)
            self.assertEqual(selection['identity']['checkpoint'], 'checkpoint-2')
            self.assertFalse((root / 'holdout/attempt').exists())
            with self.assertRaisesRegex(ValueError, 'selection already exists'):
                select(root, protocol, 60, 8 * 2**30)

    def test_incomplete_changed_and_corrupt_runs_are_rejected(self):
        for change in ('incomplete', 'report', 'checkpoint', 'manifest'):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as folder:
                root, protocol = metadata_run(Path(folder))
                if change == 'incomplete':
                    path = root / 'ledger.json'
                    value = json.loads(path.read_text()); value['status'] = 'paused'; write(path, value)
                elif change == 'report':
                    path = root / 'report.json'
                    value = json.loads(path.read_text()); value['steps'] = 4; write(path, value)
                elif change == 'checkpoint':
                    (root / 'checkpoint-2/worker-0.pt').write_bytes(b'corrupt')
                else:
                    path = Path(folder) / 'data/manifest.json'
                    value = json.loads(path.read_text()); value['splits']['holdout']['tokens'] += 1; write(path, value)
                with self.assertRaises(ValueError):
                    select(root, protocol, 60, 8 * 2**30)
                self.assertFalse((root / 'holdout').exists())

    def test_protocol_and_selection_changes_are_rejected(self):
        for name in ('protocol.txt', 'selection.json'):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as folder:
                root, protocol = metadata_run(Path(folder))
                select(root, protocol, 60, 8 * 2**30)
                path = root / 'holdout' / name
                if name == 'protocol.txt':
                    path.write_text('Changed rule')
                else:
                    value = json.loads(path.read_text()); value['run']['seconds'] = 120; write(path, value)
                with self.assertRaisesRegex(ValueError, 'selection or protocol changed'):
                    check_selection(root)

    def test_run_before_selection_and_unreserved_child_do_not_create_results(self):
        with tempfile.TemporaryDirectory() as folder:
            root, protocol = metadata_run(Path(folder))
            with self.assertRaisesRegex(ValueError, 'select the completed checkpoint'):
                launch(root)
            self.assertFalse((root / 'holdout').exists())
            select(root, protocol, 60, 8 * 2**30)
            with self.assertRaises(FileNotFoundError):
                run_child(root)
            self.assertFalse((root / 'holdout/attempt/report.json').exists())

    def test_failed_attempt_cannot_retry_or_reuse_a_stale_complete_report(self):
        with tempfile.TemporaryDirectory() as folder:
            root, protocol = metadata_run(Path(folder))
            original = file_hash(root / 'report.json')
            select(root, protocol, 60, 8 * 2**30)
            def failed(*args):
                write(root / 'holdout/attempt/report.json', {'status': 'complete'})
                return {'elapsed_seconds': 2, 'exit_code': -9, 'reason': 'wall_timeout'}
            with patch('osp_gpu.final_evaluation.supervise', side_effect=failed):
                self.assertEqual(launch(root)['status'], 'failed')
            report = json.loads((root / 'holdout/attempt/report.json').read_text())
            self.assertEqual(report['status'], 'failed')
            self.assertTrue(report['communication_is_lower_bound'])
            with patch('osp_gpu.final_evaluation.verify_data', side_effect=AssertionError('re-read consumed attempt')):
                with self.assertRaisesRegex(ValueError, 'already consumed'):
                    launch(root)
            self.assertEqual(file_hash(root / 'report.json'), original)

    def test_supervisor_exception_consumes_the_reserved_attempt(self):
        with tempfile.TemporaryDirectory() as folder:
            root, protocol = metadata_run(Path(folder))
            select(root, protocol, 60, 8 * 2**30)
            with patch('osp_gpu.final_evaluation.supervise', side_effect=RuntimeError('fixture')):
                with self.assertRaises(RuntimeError):
                    launch(root)
            ledger = json.loads((root / 'holdout/attempt/ledger.json').read_text())
            self.assertEqual((ledger['status'], ledger['seconds']), ('failed', 60))
            with self.assertRaisesRegex(ValueError, 'already consumed'):
                launch(root)


def evaluate_fixture(test, arm, cuda):
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        spec, _, protocol = fixture(root, arm, cuda)
        output = root / 'run'
        trained = train_launch(spec, output)
        test.assertEqual(trained['status'], 'complete', (output / 'session-1.log').read_text())
        training = json.loads((output / 'report.json').read_text())
        unchanged = {str(path.relative_to(output)): file_hash(path) for path in output.rglob('*') if path.is_file()}
        select(output, protocol, 60, 8 * 2**30)
        evaluated = launch(output)
        test.assertEqual(evaluated['status'], 'complete', (output / 'holdout/attempt/session-1.log').read_text())
        result = json.loads((output / 'holdout/attempt/report.json').read_text())
        test.assertEqual(result['metrics']['loss'], training['evaluations'][-1]['loss'])
        test.assertEqual(result['metrics']['target_count'], 48)
        test.assertEqual(result['metrics']['split'], 'holdout')
        test.assertTrue(result['state_unchanged'])
        test.assertEqual(result['communication']['nccl_collective_operand_bytes'], 0)
        for path, digest in unchanged.items():
            test.assertEqual(file_hash(output / path), digest)
        with test.assertRaisesRegex(ValueError, 'already consumed'):
            launch(output)


@unittest.skipUnless(os.environ.get('OSP_RUN_MODEL_TESTS') == '1', 'model execution requires opt-in')
class FinalEvaluationCPU(unittest.TestCase):
    def test_full_union_checkpoint_evaluation_preserves_training_state(self):
        evaluate_fixture(self, 'C2', False)


@unittest.skipUnless(os.environ.get('OSP_RUN_CUDA_TESTS') == '1' and torch.cuda.device_count() >= 2,
                     'requires opt-in and two CUDA devices')
class FinalEvaluationCUDA(unittest.TestCase):
    def test_ddp_diloco_and_combined_checkpoint_evaluation(self):
        for arm in ('R', 'D2', 'C2'):
            with self.subTest(arm=arm):
                evaluate_fixture(self, arm, True)

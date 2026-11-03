"""Orchestration-only regressions; no LM experiments are launched."""
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
import torch
import retry
from osp_training import budget, targetbudget, targetstudy


class Retry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2); torch.use_deterministic_algorithms(True)

    @contextmanager
    def temporary(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ('PROPOSAL.md', 'analysis.py'): shutil.copy2(retry.HERE/name, root/name)
            with patch.object(retry, 'HERE', root): yield root

    def config(self): return json.loads((retry.ORIGINAL/'results'/f'{retry.FAILED_ID}.json').read_text())['config']

    def test_scoped_routes_restore_and_single_failed_slot_preserves_history(self):
        original = (targetstudy.DIRECTORY, targetstudy.reserve, targetstudy.check_freeze,
                    targetbudget.DIRECTORY, targetbudget.LEDGER, targetbudget.CAPS, targetbudget.check_time)
        before = {name: (retry.ORIGINAL/name).read_bytes() for name in retry.HISTORY}
        with self.temporary() as root, patch.object(retry, 'ROOT', root), \
             patch.object(retry, 'check_freeze', return_value={'config': self.config()}):
            with self.assertRaisesRegex(RuntimeError, 'fixture'):
                with retry.routing():
                    targetbudget.initialize(); self.assertEqual(targetbudget.CAPS['lm_attempts'], 1)
                    wrong = dict(self.config(), seed=4)
                    with self.assertRaises(ValueError): retry.reserve(wrong)
                    attempt = retry.reserve(self.config())
                    targetbudget.finish(attempt, dict(status='censored', reason='fixture', elapsed_seconds=1., steps_completed=0, consumed_steps=32, target_status='incomplete'))
                    with self.assertRaises(ValueError): retry.reserve(self.config())
                    self.assertEqual(len(json.loads((root/'ledger.json').read_text())['attempts']), 1)
                    raise RuntimeError('fixture')
        self.assertEqual(original, (targetstudy.DIRECTORY, targetstudy.reserve, targetstudy.check_freeze,
                                    targetbudget.DIRECTORY, targetbudget.LEDGER, targetbudget.CAPS, targetbudget.check_time))
        self.assertEqual(before, {name: (retry.ORIGINAL/name).read_bytes() for name in retry.HISTORY})

    def test_active_time_and_preflight_do_not_open_old_ledger(self):
        with self.temporary(), retry.routing(), patch.object(budget, 'ledger', side_effect=AssertionError('historical ledger')):
            targetbudget.initialize()
            with targetbudget.ledger() as data: data['active_seconds_completed'] = 7200
            with self.assertRaisesRegex(TimeoutError, 'two-hour retry'): retry.check_time()
            with targetbudget.ledger() as data:
                data['active_seconds_completed'] = 0.; data['active_session_started'] = time.time()
            sample = {'pressure_level': 1, 'swapouts_pages': 1}
            with patch.object(budget, 'host_sample', side_effect=[sample, sample]), patch.object(retry.time, 'sleep') as sleep:
                retry.preflight(); sleep.assert_called_once_with(30)
            with patch.object(budget, 'host_sample', side_effect=[sample, dict(sample, pressure_level=2)]), patch.object(retry.time, 'sleep'):
                with self.assertRaises(MemoryError): retry.preflight()
            targetbudget.close_session()
            with self.assertRaises(ValueError): retry.check_time()

    def test_freeze_binds_wrapper_analysis_history_and_original_runtime(self):
        with self.temporary() as root, retry.routing():
            frozen = retry.freeze(); path = root/'freeze.json'
            with self.assertRaises(ValueError): retry.check_freeze()
            frozen['status'] = 'approved'; path.write_text(json.dumps(frozen)); retry.check_freeze()
            for field in ('wrapper_sha256', 'analysis_source_sha256', 'history_sha256'):
                changed = dict(frozen, **{field: 'changed'}); path.write_text(json.dumps(changed))
                with self.assertRaises(ValueError): retry.check_freeze()
            path.write_text(json.dumps(frozen))
            with patch.object(retry, 'provenance', return_value={}):
                with self.assertRaises(ValueError): retry.check_freeze()
            with patch.dict(retry.HISTORY, {'ledger.json': 'changed'}):
                with self.assertRaises(ValueError): retry.check_history()

    def test_original_gate_remains_exact_and_once_only_for_retry(self):
        with self.temporary() as root, retry.routing(), patch.object(targetstudy, 'check_freeze', return_value={}):
            (root/'freeze.json').write_text('{}'); digest = retry.digest(root/'freeze.json')
            row = {'id': retry.ATTEMPT_ID, 'config': self.config(), 'status': 'complete', 'target_status': 'attained',
                   'accounting_complete': True, 'steps_completed': 352, 'freeze_sha256': digest,
                   'manifest': {'compute_schedule': targetstudy.allocation('C32')['compute_schedule']},
                   'last_checkpoint': {'step': 352, 'path': 'selected', 'state_hash': 'hash'},
                   'evaluations': [{'step': s, 'split': 'monitor', 'loss': loss, 'state_hash': 'hash'} for s, loss in [(0, 3.), (160, 2.), (352, 2.)]]}
            gate = {'status': 'approved for once-only seen-holdout test', 'freeze_sha256': digest,
                    'selected_endpoints': [{'id': retry.ATTEMPT_ID, 'step': 352, 'checkpoint': 'selected', 'state_hash': 'hash', 'target_attained': True}]}
            (root/'test_gate.json').write_text(json.dumps(gate)); targetstudy.check_test_selection(row)
            for change in ({'test_status': 'failed'}, {'steps_completed': 160}):
                with self.assertRaises(ValueError): targetstudy.check_test_selection(dict(row, **change))
            row['last_checkpoint']['state_hash'] = 'different'
            with self.assertRaises(ValueError): targetstudy.check_test_selection(row)

    def test_actual_cli_analysis_and_pre_report_interruption_remain_incomplete(self):
        # Keep the same repository-relative depth so this real CLI loads the
        # frozen runtime, while every writable artifact stays in a temporary dir.
        with tempfile.TemporaryDirectory(dir=retry.ROOT/'research') as directory:
            root = Path(directory)
            for name in ('retry.py', 'analysis.py', 'PROPOSAL.md'): shutil.copy2(retry.HERE/name, root/name)
            def cli(action):
                result = subprocess.run([sys.executable, str(root/'retry.py'), action], cwd=retry.ROOT, text=True, capture_output=True, check=True)
                return json.loads(result.stdout)
            cli('init'); frozen = cli('freeze'); frozen['status'] = 'approved'
            (root/'freeze.json').write_text(json.dumps(frozen))
            result = cli('analyze'); self.assertEqual(result['clean_retry_amended_screen'], 'incomplete')
            with patch.object(retry, 'HERE', root), patch.object(retry, 'check_freeze', return_value={'config': self.config()}), \
                 patch.object(retry, 'ROOT', root), retry.routing():
                retry.reserve(self.config())
                with patch.object(targetbudget.os, 'kill', side_effect=ProcessLookupError): targetbudget.reconcile(retry.ATTEMPT_ID)
            result = cli('analyze')
            self.assertEqual(result['retry_status'], 'failed'); self.assertEqual(result['clean_retry_amended_screen'], 'incomplete')
            report = root/'results'/f'{retry.ATTEMPT_ID}.json'; data = json.loads(report.read_text()); data['accounting_complete'] = True
            report.write_text(json.dumps(data))
            with self.assertRaises(subprocess.CalledProcessError): cli('analyze')

    def test_amended_pairing_preserves_original_and_labels_recovery_lower_bounds(self):
        import analysis
        old_analysis = (retry.ORIGINAL/'analysis.json').read_bytes()
        failed = json.loads((retry.ORIGINAL/'results'/f'{retry.FAILED_ID}.json').read_text())
        row = json.loads((retry.ORIGINAL/'results/03-lm-targetquality-C32-s4.json').read_text())
        row['id'] = retry.ATTEMPT_ID; row['config']['seed'] = 5
        row['evaluations'][:3] = failed['evaluations'][:3]
        with self.temporary() as root, retry.routing(), patch.object(analysis, 'HERE', root), \
             patch.object(analysis, 'check_freeze', return_value={'runtime_source': row['runtime_source'], 'analysis': {'designation': 'fixture'}}):
            (root/'freeze.json').write_text('{}'); row['freeze_sha256'] = retry.digest(root/'freeze.json')
            reports = root/'results'; reports.mkdir(); path = reports/f'{retry.ATTEMPT_ID}.json'
            path.write_text(json.dumps(row)); result = analysis.analyze()
            self.assertEqual(result['original_primary_screen'], 'incomplete')
            self.assertEqual(result['clean_retry_amended_screen'], 'passed')
            overhead = result['failed_work_recovery_overhead']
            self.assertEqual(overhead['training_to_Q_application_bytes_lower_bound'], failed['communication']['application_bytes']+row['evaluations'][-1]['communication']['application_bytes'])
            self.assertFalse(overhead['exact_failure_inclusive_traffic_available'])
            self.assertEqual(overhead['exact_failure_inclusive_byte_screen'], 'unavailable')
            row['evaluations'][1]['state_hash'] = 'different'; path.write_text(json.dumps(row))
            self.assertEqual(analysis.analyze()['clean_retry_amended_screen'], 'failed validation')
        self.assertEqual((retry.ORIGINAL/'analysis.json').read_bytes(), old_analysis)


if __name__ == '__main__': unittest.main()

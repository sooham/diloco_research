import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
from osp_training import budget, study
from osp_training.analysis import byte_screen
from osp_training.processes import validate_record


class Phase5(unittest.TestCase):
    def test_censoring_and_invalid_test_never_pass(self):
        rows = []
        for arm in ('C32', 'D8', 'D32'):
            for seed in (1, 2, 3):
                evaluations = [{'step': step, 'split': 'monitor', 'loss': 2., 'communication': {'application_bytes': (100 if arm == 'C32' else 200)+step, 'favorable_full_baseline_bytes': 150+step}} for step in (0, 128)]
                rows.append({'config': {'stage': 'confirmation', 'arm': arm, 'seed': seed}, 'status': 'complete',
                             'accounting_complete': True, 'steps_completed': 2048, 'evaluations': evaluations,
                             'test_status': 'complete', 'test': {'loss': 2., 'complete_endpoint': True}})
        self.assertTrue(study.paired_quality(rows, 'C32', 'D8')['passes'])
        self.assertEqual(byte_screen(rows, 'C32')['status'], 'complete')
        rows[-1]['evaluations'][-1]['loss'] = 2.5
        self.assertEqual(byte_screen(rows, 'C32')['status'], 'incomplete')
        rows[0]['test_status'] = 'failed'
        self.assertEqual(study.paired_quality(rows, 'C32', 'D8')['status'], 'incomplete')

    def test_checkpoint_boundary_metadata_strict(self):
        valid = {'format': 2, 'step': 8, 'round': 1, 'snapshot_count': 1}
        validate_record(valid, {'H': 8})
        for change in ({'format': 1}, {'step': 7}, {'round': True}, {'snapshot_count': -1}):
            with self.assertRaises(ValueError): validate_record(dict(valid, **change), {'H': 8})

    def test_hard_kill_reconciliation_charges_full_cap_and_blocks_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'ledger.json'
            record = {'version': 2, 'active_session_started': None, 'active_seconds_completed': 1,
                      'attempts': [{'id': 'p5', 'phase': 5, 'kind': 'lm', 'steps': 2048, 'status': 'running', 'pid': 9999999, 'started_unix': 1}]}
            path.write_text(json.dumps(record))
            with patch.object(budget, 'LEDGER', path), patch.object(budget, 'ROOT', Path(directory)), patch('osp_training.budget.os.kill', side_effect=ProcessLookupError):
                result = budget.reconcile('p5')
                self.assertEqual(result['consumed_steps'], 2048)
                self.assertEqual(result['status'], 'failed')
                with self.assertRaises(ValueError): budget.resume_attempt('p5')

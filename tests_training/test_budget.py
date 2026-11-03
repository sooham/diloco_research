import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from osp_training import budget


class Budget(unittest.TestCase):
    def config(self, kind='lm'):
        return dict(kind=kind, stage='resource' if kind == 'lm' else 'sanity', arm='R', steps=32 if kind == 'lm' else 128, seed=0, lr=.001, fixed=False)

    def test_sessions_caps_failed_attempt_and_resume_preserve_totals(self):
        with tempfile.TemporaryDirectory() as d, patch.object(budget, 'LEDGER', Path(d) / 'ledger.json'), patch('osp_training.budget.time.time', return_value=1000):
            initial = {'version': 2, 'study_start_unix': 900, 'active_session_started': 900,
                       'active_seconds_completed': 10, 'attempts': []}
            budget.LEDGER.write_text(json.dumps(initial))
            self.assertEqual(budget.close_session(), 110)
            with patch('osp_training.budget.time.time', return_value=5000):
                with budget.ledger() as data: self.assertEqual(budget.study_seconds(data), 110)
                budget.open_session()
            with patch('osp_training.budget.time.time', return_value=5010):
                attempt = budget.reserve(self.config())
                budget.finish(attempt, {'status': 'interrupted', 'elapsed_seconds': 22, 'steps_completed': 8, 'consumed_steps': 10, 'reason': 'test'})
                resumed = budget.resume_attempt(attempt)
                self.assertEqual(resumed['previous_elapsed_seconds'], 22)
                self.assertEqual(resumed['consumed_steps'], 10)
                self.assertEqual(len(json.loads(budget.LEDGER.read_text())['attempts']), 1)
                budget.finish(attempt, {'status': 'censored', 'elapsed_seconds': 7200, 'steps_completed': 8, 'consumed_steps': 10, 'reason': 'cap'})
                with self.assertRaises(ValueError): budget.resume_attempt(attempt)
                with budget.ledger() as data: data['active_seconds_completed'] = 86400
                with self.assertRaises(ValueError): budget.reserve(self.config())

    def test_fixed_lm_and_oversize_attempt_rejected(self):
        cfg = self.config(); cfg['fixed'] = True
        with self.assertRaises(ValueError): budget.reserve(cfg)
        cfg = self.config(); cfg['steps'] = 33
        with self.assertRaises(ValueError): budget.reserve(cfg)

    def test_replayed_evaluation_excluded_without_erasing_cost(self):
        from osp_training.run import rewind_report
        report = {'evaluations': [{'step': 0}, {'step': 128}, {'step': 256}], 'evaluation_seconds': 51, 'snapshot_count': 3}
        rewind_report(report, 128)
        self.assertEqual([e['step'] for e in report['evaluations']], [0, 128])
        self.assertEqual(report['discarded_evaluations'], [{'step': 256}])
        self.assertEqual(report['evaluation_seconds'], 51)
        self.assertEqual(report['snapshot_count'], 3)

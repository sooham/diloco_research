import json
import tempfile
import unittest
from pathlib import Path
from argparse import Namespace
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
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

    def test_newer_checkpoint_than_report_fails_closed(self):
        from osp_training.run import validate_resume_report
        checkpoint = {'step': 128, 'snapshot_count': 3, 'state_hash': 'new'}
        report = {'last_checkpoint': {'step': 64, 'state_hash': 'old'}, 'steps_completed': 64, 'snapshot_count': 2}
        with self.assertRaisesRegex(ValueError, 'checkpoint/report skew'):
            validate_resume_report(report, checkpoint)
        report.update(last_checkpoint={'step': 128, 'state_hash': 'new'}, steps_completed=128)
        with self.assertRaisesRegex(ValueError, 'checkpoint/report skew'):
            validate_resume_report(report, checkpoint)
        # Report may include evaluations newer than the checkpoint; rewind retains their costs.
        report.update(snapshot_count=4, steps_completed=256)
        validate_resume_report(report, checkpoint)

    def test_runner_skew_retains_cost_and_never_loads_or_trains(self):
        from osp_training import run
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); attempt = '01-lm-tuning-R'
            out = root / '.phase4/runs' / attempt
            (out / 'source').mkdir(parents=True)
            checkpoint = out / 'checkpoint-128'; checkpoint.mkdir()
            (checkpoint / 'complete.json').write_text(json.dumps({'step': 128, 'snapshot_count': 3, 'state_hash': 'new'}))
            reports = root / 'research/phase4/results'; reports.mkdir(parents=True)
            original = {'id': attempt, 'steps_completed': 64, 'snapshot_count': 2,
                        'last_checkpoint': {'step': 64, 'state_hash': 'old'}, 'evaluations': [{'step': 0}, {'step': 64}],
                        'evaluation_seconds': 12, 'checkpoint_bytes_written': 12345, 'compute_seconds': 20,
                        'checkpoint_seconds': 2, 'resources': []}
            path = reports / (attempt + '.json'); path.write_text(json.dumps(original))
            sample = {'rss_bytes': 1, 'peak_process_rss_bytes': 1, 'host_occupied_bytes': 1}
            cfg = self.config(); cfg.update(stage='tuning', steps=256)
            with (patch.object(run, 'ROOT', root), patch.object(run, 'resume_attempt', return_value={'previous_elapsed_seconds': 50, 'consumed_steps': 128}),
                  patch.object(run, 'Guard') as guard, patch.object(run, 'Stream') as stream,
                  patch.object(run.Training, 'load') as load, patch.object(run, 'finish') as finish,
                  patch.object(run, 'provenance', return_value={}), patch.object(run.subprocess, 'check_output', return_value='revision'),
                  patch.object(run.torch, 'set_num_threads'), patch.object(run.torch, 'set_num_interop_threads'),
                  redirect_stdout(StringIO()), redirect_stderr(StringIO())):
                guard.return_value.samples = [sample]
                stream.return_value.state.return_value = {}
                stream.return_value.unique_segments.return_value = 512
                self.assertEqual(run.run(Namespace(**cfg), resume_id=attempt), 1)
                load.assert_not_called()
                stream.return_value.next.assert_not_called()
                finish.assert_called_once()
            result = json.loads(path.read_text())
            self.assertEqual(result['status'], 'failed')
            self.assertIn('checkpoint/report skew', result['reason'])
            self.assertGreaterEqual(result['elapsed_seconds'], 50)
            self.assertEqual(result['consumed_steps'], 128)
            self.assertEqual(result['snapshot_count'], 2)
            self.assertEqual(result['evaluation_seconds'], 12)
            self.assertEqual(result['checkpoint_bytes_written'], 12345)
            self.assertNotIn('discarded_snapshot_count', result)

"""Exercise the real Makefile with dry runs and disposable log directories."""
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]


class MakefileTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.workspace = Path(directory.name).resolve()

    def make(self, *args):
        return subprocess.run(['make', f'PYTHON={sys.executable}', f'WORKSPACE={self.workspace}',
                               *args], cwd=ROOT, text=True, capture_output=True, check=True).stdout

    def test_help_and_launches(self):
        self.assertIn('make clean-preview', self.make())
        for target, config in [('ddp-matched', 'r'), ('diloco', 'd50'), ('sdp', 'o'), ('c50', 'c50')]:
            with self.subTest(target=target):
                text = self.make('-n', target)
                self.assertIn(f'/osp-plans/screening-60m-seed7/{config}.json', text)
                self.assertIn('/osp-runs/screening-60m-seed7"', text)
                self.assertIn('--tensorboard --tensorboard-dir', text)
        self.assertIn('/osp-plans/other/r.json', self.make('-n', 'ddp', 'STUDY=other'))
        self.assertFalse(list(self.workspace.iterdir()))

    def fixture(self, name, status='complete', study='screening-60m-seed7', limit=1):
        run = self.workspace / 'osp-runs' / study / name
        events = self.workspace / 'osp-tensorboard' / study / name
        run.mkdir(parents=True)
        events.mkdir(parents=True)
        (run / 'ledger.json').write_text(json.dumps({
            'status': status, 'binding': 'test', 'spec': {'run': {'max_sessions': limit}},
            'sessions': [{}]}))
        (events / 'run.json').write_text(json.dumps({'output': str(run), 'binding': 'test'}))
        for file in ('ledger.lock', 'report.json', 'rounds.jsonl', 'session-1.log'):
            (run / file).touch()
        (run / 'checkpoint-50').mkdir()
        event = events / 'events.out.tfevents.test'
        event.touch()
        return run / 'session-1.log', event

    def test_preview_and_selective_archive(self):
        log, event = self.fixture('DDP')
        self.assertIn(str(event), self.make('clean-preview'))
        self.assertTrue(event.exists())
        self.assertFalse((self.workspace / 'osp-log-archive').exists())
        self.make('clean-tensorboard')
        self.assertTrue(log.exists())
        self.assertFalse(event.exists())
        self.make('clean-logs')
        self.assertFalse(log.exists())
        for path in (log, event):
            self.assertEqual(len(list((self.workspace / 'osp-log-archive').rglob(path.name))), 1)
        for name in ('ledger.json', 'rounds.jsonl', 'report.json', 'checkpoint-50'):
            self.assertTrue((log.parent / name).exists())

    def test_clean_respects_running_locked_and_other_studies(self):
        inactive = self.fixture('DiLoCo-H50', 'paused')
        locked = self.fixture('locked')
        protected = [locked, self.fixture('active', 'running'), self.fixture('paused', 'paused', limit=2),
                     self.fixture('DDP', study='other')]
        with locked[0].with_name('ledger.lock').open('rb') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self.make('clean')
        self.assertFalse(any(p.exists() for p in inactive))
        self.assertTrue(all(p.exists() for pair in protected for p in pair))
        with self.assertRaises(subprocess.CalledProcessError):
            self.make('clean', 'STUDY=..')

"""Exercise the real Makefile with dry runs and disposable log directories."""
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]


class MakefileTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.workspace = Path(directory.name).resolve()

    def make(self, *args):
        return subprocess.run(['make', f'PYTHON={sys.executable}', f'WORKSPACE={self.workspace}',
                               *args], cwd=ROOT, text=True, capture_output=True, check=True).stdout

    def test_venv_creates_once_and_checks_existing_environment(self):
        uv = self.workspace / 'uv'
        uv.write_text("""#!/bin/sh
set -eu
echo "$*" >> "$0.log"
if [ "$1" = venv ]; then
    mkdir -p "$4/bin"
    touch "$4/pyvenv.cfg"
    printf '#!/bin/sh\\nexit 0\\n' > "$4/bin/python"
    chmod +x "$4/bin/python"
fi
""")
        uv.chmod(0o755)
        for _ in range(2):
            self.make('venv', f'UV={uv}', 'BASE_PYTHON=/venv/main/bin/python')
        env = self.workspace / 'osp-env'
        checks = [f'pip install --python {env}/bin/python --index-strategy unsafe-first-match '
                  '-r osp_gpu/requirements.blackwell.lock',
                  f'pip check --python {env}/bin/python']
        self.assertEqual((self.workspace / 'uv.log').read_text().splitlines(),
                         [f'venv --python /venv/main/bin/python {env}', *checks, *checks])

    def test_venv_preserves_an_unrecognized_directory(self):
        env = self.workspace / 'osp-env'
        env.mkdir()
        (env / 'keep').touch()
        with self.assertRaises(subprocess.CalledProcessError) as error:
            self.make('venv', 'UV=/usr/bin/false')
        self.assertIn('Refusing to overwrite', error.exception.stderr)
        self.assertTrue((env / 'keep').exists())

    def test_download_dry_run_uses_project_python_and_workspace(self):
        text = self.make('-n', 'download-c4')
        self.assertIn('requirements.blackwell.lock', text)
        self.assertIn(f'"{self.workspace}/osp-env/bin/python" -m osp_gpu.scripts.prepare_full_c4', text)
        self.assertIn(f'--data-root "{self.workspace}/osp-data/c4-full" --tokenizer-threads "4" --shard-workers "auto"', text)
        custom = self.make('-n', 'download-c4', 'C4_ROOT=/data/c4', 'TOKENIZER_THREADS=8', 'SHARD_WORKERS=3')
        self.assertIn('--data-root "/data/c4" --tokenizer-threads "8" --shard-workers "3"', custom)
        self.assertFalse(list(self.workspace.iterdir()))

    def test_full_c4_uses_uncapped_resumable_comparison_cache(self):
        from osp_gpu.scripts import prepare_full_c4
        manifest = {'splits': {'train': {'tokens': 123}}}
        with patch.object(prepare_full_c4, 'prepare', return_value=(manifest, 1.0)) as prepare:
            prepare_full_c4.main(['--data-root', str(self.workspace), '--tokenizer-threads', '8',
                                  '--shard-workers', '3'])
        (root, dataset), options = prepare.call_args
        self.assertEqual(root, self.workspace)
        self.assertEqual(options, {'resume': True, 'tokenizer_threads': 8, 'shard_workers': 3})
        self.assertEqual(dataset['cache_layout'], 'sharded')
        train = dataset['splits']['train']
        self.assertEqual(train['files'], [f'en/c4-train.{i:05d}-of-01024.json.gz' for i in range(1024)])
        self.assertIsNone(train['max_bytes'])
        self.assertIsNone(train['max_documents'])
        self.assertFalse(list(self.workspace.iterdir()))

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

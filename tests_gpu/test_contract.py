import json
import os
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from osp_gpu.contract import matrix, flops, verify_data
from osp_gpu.guard import locked, reserve, finish, supervise
from osp_gpu.runtime import configuration


class Contract(unittest.TestCase):
    def test_common_budget_and_no_quality_threshold(self):
        contract = matrix()
        self.assertEqual(sum(r['seconds'] for r in contract['rows']), 6000)
        self.assertIsNone(contract['quality_target'])
        rows = [r for r in contract['rows'] if r['stage'] == 'C']
        self.assertEqual([r['steps'] for r in rows], [512, 512, 736])
        for row in rows:
            self.assertEqual(len(row['evaluation_steps']), 9)
            cfg = configuration('lm', row['arm'], 7, .001, model_size='small')
            self.assertLessEqual(row['steps']*flops(cfg), row['compute_schedule']['budget'])

    def test_data_mismatch_and_persistent_no_retry_ledger(self):
        with tempfile.TemporaryDirectory() as root:
            Path(root, 'manifest.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'manifest mismatch'): verify_data(root)
            row = matrix()['rows'][1]
            with locked(root):
                self.assertEqual(reserve(root, row), (600, 1))
                finish(root, row['id'], {'elapsed_seconds': 12}, 'paused')
                self.assertEqual(reserve(root, row, resume=True), (588, 2))
                finish(root, row['id'], {'elapsed_seconds': 8}, 'complete')
                with self.assertRaisesRegex(ValueError, 'already used'): reserve(root, row)
            self.assertEqual(json.loads(Path(root, 'ledger.json').read_text())['attempts'][row['id']]['seconds'], 20)

    def test_timeout_kills_entire_process_group(self):
        with tempfile.TemporaryDirectory() as root:
            pidfile=Path(root)/'child.pid'
            code='import subprocess,sys,time; from pathlib import Path; p=subprocess.Popen([sys.executable,"-c","import time;time.sleep(100)"]);Path(sys.argv[1]).write_text(str(p.pid));time.sleep(100)'
            command = [sys.executable, '-c', code, str(pidfile)]
            result = supervise(command, Path(root)/'log', .4, 1024**3)
            self.assertEqual(result['reason'], 'wall_timeout')
            self.assertLess(result['elapsed_seconds'], 4)
            self.assertEqual(result['exit_code'], -signal.SIGKILL)
            pid=int(pidfile.read_text())
            state=subprocess.run(['ps','-o','stat=','-p',str(pid)],capture_output=True,text=True).stdout.strip()
            self.assertTrue(not state or state.startswith('Z'), state)


if __name__ == '__main__': unittest.main()

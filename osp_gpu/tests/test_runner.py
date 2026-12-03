"""Supervisor failure tests use mocked children and never execute a model."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from osp_gpu.run import launch
from osp_gpu.tests.test_config import specification
from osp_gpu.utils import write


class Runner(unittest.TestCase):
    def test_supervisor_failure_overrides_stale_complete_report(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            def failed_child(*args):
                write(root / 'report.json', {'status': 'complete'})
                return {'elapsed_seconds': 2, 'exit_code': -9, 'reason': 'wall_timeout'}
            with patch('osp_gpu.run.supervise', side_effect=failed_child):
                result = launch(specification(), root)
            self.assertEqual(result['status'], 'failed')
            self.assertTrue(json.loads((root / 'report.json').read_text())['communication_is_lower_bound'])
            self.assertEqual(json.loads((root / 'ledger.json').read_text())['status'], 'failed')
            with self.assertRaises(ValueError):
                launch(specification(), root, resume=True)

    def test_supervisor_exception_consumes_reserved_time(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch('osp_gpu.run.supervise', side_effect=RuntimeError('fixture')):
                with self.assertRaises(RuntimeError):
                    launch(specification(), root)
            ledger = json.loads((root / 'ledger.json').read_text())
            self.assertEqual(ledger['seconds'], 30)
            self.assertEqual(ledger['status'], 'failed')

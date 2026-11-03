from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from osp_gpu.contract import matrix, write
from osp_gpu.pilot import artifact_hashes, expected_spec, validate_child, validate_completed
from osp_gpu.report import analyze


class Gates(unittest.TestCase):
    def test_failed_supervisor_and_tampered_checkpoint_reject_gate(self):
        row=matrix()['rows'][1]
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); output=root/row['id']; checkpoint=output/'checkpoint'
            checkpoint.mkdir(parents=True)
            (checkpoint/'worker.pt').write_bytes(b'bounded fixture')
            write(checkpoint/'complete.json',{'files':{'worker.pt':{'hash':sha256(b'bounded fixture').hexdigest()}}})
            spec=expected_spec(row); write(output/'spec.json',spec)
            report={'id':row['id'],'status':'complete','hardware_gate_passed':True,'spec':spec,
                    'freeze_sha256':'fixture','checkpoint':'checkpoint'}
            write(output/'report.json',report)
            entry={'status':'complete','binding':{'freeze_sha256':'fixture'},
                   'sessions':[{'exit_code':0,'artifacts':artifact_hashes(output,report)}]}
            write(root/'ledger.json',{'attempts':{row['id']:entry}})
            with patch('osp_gpu.pilot.binding',return_value={'freeze_sha256':'fixture'}):
                validate_completed(root,row,root)
                entry['status']='failed'; write(root/'ledger.json',{'attempts':{row['id']:entry}})
                with self.assertRaisesRegex(ValueError,'supervisor gate'): validate_completed(root,row,root)
                entry['status']='complete';write(root/'ledger.json',{'attempts':{row['id']:entry}})
                (checkpoint/'worker.pt').write_bytes(b'corrupt')
                with self.assertRaisesRegex(ValueError,'artifact hash'):validate_completed(root,row,root)

    def test_internal_child_cannot_change_steps(self):
        spec=expected_spec(matrix()['rows'][1]);spec['steps']+=32
        with self.assertRaisesRegex(ValueError,'frozen allocation'): validate_child(Path('/unused'),spec,Path('/unused'))

    def test_analysis_preserves_failed_allocations_and_overrides_stale_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            write(root/'B-D8/report.json',{'id':'B-D8','stage':'B','status':'complete','accounting_complete':True,
                                         'spec':{},'evaluations':[]})
            write(root/'B-C32/report.json',{'id':'B-C32','status':'failed'})
            write(root/'ledger.json',{'attempts':{'B-D8':{'status':'failed','sessions':[{'exit_code':-9}]}}})
            result=analyze(root)
            self.assertEqual(len(result['rows']),2)
            self.assertFalse(any(r['accounting_complete'] for r in result['rows']))
            self.assertEqual(next(r for r in result['rows'] if r['id']=='B-D8')['status'],'failed')


if __name__ == '__main__': unittest.main()

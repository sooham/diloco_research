"""Stage E offline plan, calibration, clock and reporting regression tests."""
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest

from ..optim import schedule
from ..run import resolve
from ..stress.plan import digest, read
from ..utils import write
from .analysis import analyze
from .plan import E, calibration, generate, names, parent
from .report import markdown
from .runner import reservation
from .test_analysis import fixture


class LongStudy(unittest.TestCase):
    def test_expansion_and_binding(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            specs, plans = generate(root, check=False)
            self.assertEqual((specs, plans), generate(root))
            self.assertEqual(len(specs), 24)
            self.assertEqual(len({digest(v['dataset']) for v in specs.values()}), 1)
            for scale in E['scales']:
                matrix = plans[scale]['screens']
                self.assertEqual(sum(p['rounds'] for p in matrix.values()), 1125)
                self.assertEqual(sum(p['tokens'] for p in matrix.values()), 12 * 655360000)
                for i, k in enumerate(names(scale)):
                    spec, c, _ = resolve(specs[k])
                    self.assertEqual(c['H'], [50,100,200,400][i%4])
                    self.assertEqual(c['coverage'], [1.,.75,.50][i//4])
                    self.assertEqual(c['model']['n_embd'], 896 if scale=='150M' else 1536)
                    self.assertEqual(spec['run']['evaluation_interval'],400)
                    self.assertEqual(spec['run']['max_sessions'],1)
                    self.assertEqual(len(spec['dataset']['splits']['train']['files']),4)
                    self.assertEqual(matrix[k]['parent'],parent(scale,i))
                    self.assertEqual(schedule(c['lr'],9999,c['compute_schedule'],c['lr_schedule']),.0004)
                    self.assertEqual(matrix[k]['masks'],matrix[names(scale)[4*(i//4)]]['masks'])
            (root/'plans/150M/E-150M-01.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'changed'):
                generate(root)

    def test_all_targets_bound_and_verified(self):
        for scale in E['scales']:
            profiles, curves, frozen, rules = fixture(scale)
            refs = {k:curves[k] for k in names(scale)[:4]}
            self.assertEqual(calibration(scale,refs,frozen['reports']),frozen)
            with self.assertRaisesRegex(ValueError, 'four'):
                calibration(scale,curves,frozen['reports'])
            for remove in [None,names(scale)[0]]:
                if remove:
                    del curves[remove]
                tables=analyze(scale,profiles,curves,frozen,rules)
                tables['resources']=[]
                with TemporaryDirectory() as base:
                    md=markdown(Path(base),scale,tables,[])
                self.assertIn('Q4',md)
                self.assertIn('vs H400',md)
                if remove:
                    self.assertIn('Incomplete Q4',md)

    def test_clock_counts_gaps_and_no_retry(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            now=time.time()
            def write_clock(start):
                write(root/'clock.json',dict(identity=digest({}),seconds=64800,start=start,deadline=start+64800))
            write_clock(now-600)
            with reservation(root,{},'sample') as item:
                self.assertLessEqual(item['limit'],64200)
            self.assertEqual(read(root/'attempts/sample.json')['status'],'complete')
            with self.assertRaises(ValueError), reservation(root,{},'sample'):
                self.fail()
            with self.assertRaisesRegex(RuntimeError, 'cancel'),reservation(root,{},'broken'):
                raise RuntimeError('cancel')
            self.assertEqual(read(root/'attempts/broken.json')['status'],'incomplete')
            write_clock(now-64801)
            with self.assertRaises(TimeoutError),reservation(root,{},'late'):
                self.fail()
            self.assertFalse((root/'attempts/late.json').exists())


if __name__=='__main__':
    unittest.main()

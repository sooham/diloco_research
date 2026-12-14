"""The performance controls must not change the experiment being timed."""
import json
from pathlib import Path
import unittest

from osp_gpu.run import resolve
from osp_gpu.scripts.profile_four import plan


class FourGPUProfile(unittest.TestCase):
    def test_compare_execution_only(self):
        catalog = json.loads((Path(__file__).resolve().parents[1] / 'diloco.json').read_text())
        for scale, count in [('150M', 151181184), ('400M', 388929024)]:
            architecture = {**catalog['common']['model'], **catalog['variants']['diloco_' + scale]['model']}
            for arm in ('R', 'O', 'D50', 'C50'):
                with self.subTest(scale=scale, arm=arm):
                    before = plan('/no/data', scale, arm, 'stock')
                    after = plan('/no/data', scale, arm, 'compiled')
                    self.assertEqual(before['model'], architecture)
                    self.assertEqual(set(before['dataset']['splits']), {'train', 'monitor'})
                    self.assertFalse(before['run']['allow_data_reuse'])
                    self.assertEqual(before['execution']['devices'], [f'cuda:{i}' for i in range(4)])
                    self.assertEqual(before['training']['batch_size'], 64 if arm.endswith('50') else 512)
                    self.assertEqual(before['run']['steps'], 50 if arm.endswith('50') else 8)
                    self.assertEqual(resolve(after)[1]['P'], count)
                    for key in (('compile_ddp', 'fused_ce') if arm == 'R' else ('compile_local',)):
                        self.assertTrue(after['execution'].pop(key))
                    self.assertEqual(before, after)

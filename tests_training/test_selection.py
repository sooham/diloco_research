import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from osp_training import summarize


def trial(arm, lr):
    return {'id': arm+str(lr), 'config': {'arm': arm, 'lr': lr}, 'runtime_source': {'fixed': 'source'},
            'data_manifest': {'hash': 'dataset'}, 'evaluations': [{'split': 'tune', 'step': 128, 'loss': 3.0},
                                                               {'split': 'tune', 'step': 256, 'loss': 2.8}]}


class Selection(unittest.TestCase):
    def test_tie_and_duplicate_evaluation_rejection(self):
        rows = [trial(arm, lr) for arm in ('R', 'O', 'D8') for lr in (.0003, .001)]
        with tempfile.TemporaryDirectory() as d, patch.object(summarize, 'ROOT', Path(d)), patch.object(summarize, 'completed', return_value=rows):
            (Path(d) / 'research/phase4').mkdir(parents=True)
            selected = summarize.select()
            self.assertTrue(all(v['lr'] == .0003 for v in selected['decisions'].values()))
            rows[0]['evaluations'].append(rows[0]['evaluations'][-1])
            with self.assertRaises(ValueError): summarize.select()

    def test_freeze_uses_both_last_two_and_selected_source(self):
        rows = [trial(arm, lr) for arm in ('R', 'O', 'D8') for lr in (.0003, .001)]
        with tempfile.TemporaryDirectory() as d, patch.object(summarize, 'ROOT', Path(d)):
            root = Path(d)
            (root / 'research/phase4').mkdir(parents=True)
            (root / 'research/phase2').mkdir(parents=True)
            (root / 'research/phase2/EXPERIMENTS.md').write_text('fixture contract')
            with patch.object(summarize, 'completed', return_value=rows): summarize.select()
            targets = []
            for arm, loss in [('D8', 2.6), ('D32', 2.7)]:
                r = trial(arm, .0003)
                r['steps_completed'] = 2048
                r['evaluations'] = [{'split': 'monitor', 'step': s, 'loss': l}
                                    for s, l in [(0, 3.), (1920, loss), (2048, loss+.02)]]
                targets.append(r)
            with patch.object(summarize, 'completed', return_value=targets):
                self.assertAlmostEqual(summarize.freeze()['Q'], 2.63)
                targets[0]['runtime_source'] = targets[1]['runtime_source'] = {'changed': 'source'}
                with self.assertRaises(ValueError): summarize.freeze()
                for target in targets:
                    target['runtime_source'] = {'fixed': 'source'}
                    target['evaluations'][0]['loss'] = 2.62
                with self.assertRaisesRegex(ValueError, 'useful baseline gate failed'): summarize.freeze()
                targets[0]['evaluations'].pop()
                with self.assertRaisesRegex(ValueError, 'missing, repeated, or invalid'): summarize.freeze()

from argparse import Namespace
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import StringIO
import json
import math
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
import torch
from osp_training import budget, targetbudget, targetstudy
from osp_training.data import Stream
from osp_training.engine import Training, schedule
from osp_training.processes import ProcessTraining


class TargetStudy(unittest.TestCase):
    def config(self, seed=4, arm='D8'):
        return dict(kind='lm', stage='targetquality', arm=arm, seed=seed, lr=.001,
                    steps=targetstudy.allocation(arm)['steps'], coverage=.5 if arm == 'C32' else 1., fixed=False, concurrent=False)

    def test_two_budget_cap_separate_from_schedule_and_full_round_grids(self):
        for arm, steps, cost in [('D8', 4088, 8741453056), ('D32', 4096, 8737619776), ('C32', 6048, 5893272128)]:
            plan = targetstudy.allocation(arm); h = plan['H']; b = targetstudy.BUDGET
            self.assertEqual(plan['steps'], steps)
            self.assertEqual(plan['compute_schedule'], {'budget': b, 'per_step': cost})
            self.assertEqual(plan['maximum_training_flops'], 2*b)
            self.assertLessEqual(steps*cost, 2*b); self.assertGreater((steps+h)*cost, 2*b)
            grid = plan['evaluation_steps']; self.assertEqual(len(set(grid)), 33)
            self.assertEqual((grid[0], grid[-1]), (0, steps))
            for k, step in enumerate(grid):
                self.assertEqual(step % h, 0)
                self.assertLessEqual(step*cost*16, k*b); self.assertGreater((step+h)*cost*16, k*b)
            for step in range(math.ceil(b/cost), steps): self.assertEqual(schedule(.001, step, plan['compute_schedule']), .0001)

    def test_native_and_ipc_agree_through_floor_and_checkpoint_reload(self):
        torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
        compute = {'budget': 64, 'per_step': 1}
        for arm in ('D32', 'C32'):
            with self.subTest(arm=arm), tempfile.TemporaryDirectory() as directory:
                cp = Path(directory)/'checkpoint'; ref = Training('residual', arm, seed=4, compute_schedule=compute)
                stream = Stream('residual', 4)
                with ProcessTraining('residual', arm, seed=4, compute_schedule=compute, timeout=15) as train:
                    train.advance(); train.advance(); train.save(cp, {}); train.advance()
                    for _ in range(96): ref.advance(stream.next())
                    expected = train.state_hash(); self.assertEqual(expected, ref.state_hash())
                with ProcessTraining('residual', arm, seed=4, compute_schedule=compute, checkpoint=cp, timeout=15) as resumed:
                    resumed.advance(); self.assertEqual(resumed.state_hash(), expected)
                with self.assertRaisesRegex(ValueError, 'incompatible checkpoint'):
                    ProcessTraining('residual', arm, seed=4, compute_schedule={'budget': 128, 'per_step': 1}, checkpoint=cp)

    def test_separate_ledger_fixed_nine_attempts_failed_slots_and_time_caps(self):
        historical = budget.LEDGER.read_bytes()
        with tempfile.TemporaryDirectory() as directory, patch.object(targetbudget, 'DIRECTORY', Path(directory)), \
             patch.object(targetbudget, 'LEDGER', Path(directory)/'ledger.json'), \
             patch.object(targetbudget, 'PREPARATION_START', time.time()-10), patch.object(targetstudy, 'check_freeze', return_value={}):
            targetbudget.initialize()
            with self.assertRaises(FileExistsError): targetbudget.initialize()
            with self.assertRaises(ValueError): targetstudy.reserve(self.config(4, 'C32'))
            for seed, arm in targetstudy.ORDER:
                attempt = targetstudy.reserve(self.config(seed, arm))
                with self.assertRaises(ValueError): targetstudy.reserve(self.config(seed, arm))
                targetbudget.finish(attempt, dict(status='failed', elapsed_seconds=1, steps_completed=0,
                                                  consumed_steps=targetstudy.allocation(arm)['H'], reason='fixture', target_status='incomplete'))
            with self.assertRaises(ValueError): targetstudy.reserve(self.config(4, 'D8'))
            with targetbudget.ledger() as data:
                self.assertEqual(len(data['attempts']), 9)
                data['active_seconds_completed'] = 21600
            with self.assertRaises(TimeoutError): targetbudget.check_time()
            with patch.object(budget, 'ledger', side_effect=AssertionError('old ledger opened')), \
                 patch.object(budget, 'host_sample', return_value={'rss_bytes': 1, 'peak_process_rss_bytes': 1, 'swapouts_pages': 0, 'pressure_level': 1}):
                with self.assertRaises(TimeoutError): budget.Guard(time.monotonic(), 'lm', study_check=targetbudget.check_time)
                with self.assertRaises(TimeoutError): budget.Guard(time.monotonic()-7201, 'lm', study_check=lambda: None)
                budget.Guard(time.monotonic(), 'lm', study_check=lambda: None)
            targetbudget.close_session()
            with self.assertRaises(TimeoutError): targetbudget.open_session()
        self.assertEqual(budget.LEDGER.read_bytes(), historical)

    def test_hard_kill_consumes_cap_and_test_is_once_only(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(targetbudget, 'DIRECTORY', Path(directory)), \
             patch.object(targetbudget, 'LEDGER', Path(directory)/'ledger.json'), \
             patch.object(targetbudget, 'PREPARATION_START', time.time()-1), patch.object(targetstudy, 'check_freeze', return_value={}):
            targetbudget.initialize(); attempt = targetstudy.reserve(self.config())
            with patch.object(targetbudget.os, 'kill', side_effect=ProcessLookupError): row = targetbudget.reconcile(attempt)
            self.assertEqual((row['status'], row['consumed_steps'], row['target_status']), ('failed', 4088, 'incomplete'))
            self.assertFalse(json.loads((Path(directory)/'results'/f'{attempt}.json').read_text())['accounting_complete'])
            targetbudget.begin_test(attempt)
            with self.assertRaises(ValueError): targetbudget.close_session()
            with patch.object(targetbudget.os, 'kill', side_effect=ProcessLookupError): row = targetbudget.reconcile(attempt)
            self.assertEqual(row['test_status'], 'failed')
            with self.assertRaises(ValueError): targetbudget.begin_test(attempt)
            targetbudget.close_session()

    def test_first_crossing_requires_consecutive_declared_observations(self):
        grid = targetstudy.allocation('C32')['evaluation_steps']
        rows = [dict(step=s, split='monitor', loss=l) for s, l in zip(grid, [3., 2., 3., 2., 2.])]
        self.assertIsNone(targetstudy.first_crossing(rows[:4], 'C32'))
        self.assertIs(targetstudy.first_crossing(rows, 'C32'), rows[-1])
        rows[-1]['loss'] = float('nan'); self.assertIsNone(targetstudy.first_crossing(rows, 'C32'))
        rows[-1]['step'] += 32
        with self.assertRaises(ValueError): targetstudy.first_crossing(rows, 'C32')

    def test_freeze_binds_history_analysis_schedule_and_seen_manifest(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(targetstudy, 'DIRECTORY', Path(directory)):
            (Path(directory)/'PROPOSAL.md').write_text('fixture')
            frozen = targetstudy.freeze(); path = Path(directory)/'freeze.json'
            with self.assertRaises(ValueError): targetstudy.check_freeze()
            frozen['status'] = 'approved'; path.write_text(json.dumps(frozen)); targetstudy.check_freeze()
            for key, value in [('analysis', {}), ('maximum_training_flops', targetstudy.BUDGET), ('history_sha256', {}), ('seen_test_manifest_sha256', 'changed')]:
                changed = dict(frozen, **{key: value}); path.write_text(json.dumps(changed))
                with self.assertRaises(ValueError): targetstudy.check_freeze()

    def test_runner_stops_saves_second_crossing_and_preserves_censoring_or_failure(self):
        from osp_training import phase5
        for losses, failure, expected in [([3., 2., 2., 1.], False, ('complete', 'attained', 4)),
                                           ([3., 2., 3., 2.], False, ('complete', 'right_censored', 6)),
                                           ([3.], True, ('censored', 'incomplete', 0))]:
            with self.subTest(expected=expected), tempfile.TemporaryDirectory() as directory:
                root = Path(directory); reports = root/'research/phase5_target'; reports.mkdir(parents=True)
                (reports/'freeze.json').write_text('{}')
                data = root/'.phase4/data'; data.mkdir(parents=True); (data/'manifest.json').write_text('{"hash":"data"}')
                args = Namespace(arm='D8', stage='targetquality', seed=4, steps=6, lr=.001, coverage=1., concurrent=False, resume_id=None)
                plan = {'steps': 6, 'H': 2, 'evaluation_steps': [0, 2, 4, 6], 'maximum_training_flops': 6, 'compute_schedule': {'budget': 3, 'per_step': 1}}
                stats = {'application_bytes': 1, 'by_category': {}, 'payload_by_category': {}, 'messages_by_category': {}}
                with (patch.object(phase5, 'ROOT', root), patch.object(targetstudy, 'DIRECTORY', reports),
                      patch.object(targetstudy, 'allocation', return_value=plan), patch.object(targetstudy, 'reserve', return_value='fixture'),
                      patch.object(targetbudget, 'finish') as finish, patch.object(phase5, 'finish', side_effect=AssertionError('historical finish')),
                      patch.object(phase5, 'provenance', return_value={'sources': {}}), patch.object(phase5.subprocess, 'check_output', return_value='revision'),
                      patch.object(phase5, 'Monitor') as monitor, patch.object(phase5, 'ProcessTraining') as process,
                      patch.object(phase5, 'communication', return_value=stats), patch.object(phase5, 'flops', return_value=1),
                      patch.object(phase5.torch, 'set_num_interop_threads'), redirect_stdout(StringIO()), redirect_stderr(StringIO())):
                    monitor.return_value.guard.samples = [{'rss_bytes': 1}]; monitor.return_value.samples = []; monitor.return_value.error = None
                    train = process.return_value
                    train.cfg = {'H': 2, 'data_hash': 'data', 'shapes': {'x': [1]}, 'holders': {'x': [0]}, 'training_payload_bytes_per_round': 0}
                    train.step = train.round = 0; train.snapshot_count = 1
                    train.evaluate.side_effect = lambda split: dict(step=train.step, split=split, loss=losses[train.step//2], evaluation_seconds=0., target_count=131072)
                    def advance():
                        if failure: raise MemoryError('fixture resource stop')
                        train.step += 2; train.round += 1
                        return {'workers': {}, 'synchronization_seconds': 0.}
                    def save(path, extra):
                        path.mkdir(); (path/'complete.json').write_text('{}')
                        return {'state_hash': 'hash', 'files': {}}
                    train.advance.side_effect = advance; train.save.side_effect = save
                    train.inspect.return_value = {}; train.state_hash.return_value = 'hash'
                    self.assertEqual(phase5.run(args, target_quality=True), int(failure)); finish.assert_called_once()
                    self.assertIs(monitor.call_args.kwargs['study_check'], targetbudget.check_time)
                    self.assertEqual(train.advance.call_count, 1 if failure else expected[2]//2)
                row = json.loads((reports/'results/fixture.json').read_text())
                self.assertEqual((row['status'], row['target_status'], row['steps_completed']), expected)
                self.assertEqual(row['accounting_complete'], not failure)
                if failure: self.assertEqual(row['consumed_steps'], 2)
                else: self.assertEqual(row['last_checkpoint']['step'], expected[2])

    def stopped_row(self, arm='C32', seed=4, loss=2.):
        grid = targetstudy.allocation(arm)['evaluation_steps'][:3]; end = grid[-1]
        return {'id': f'{arm}-{seed}', 'config': {'arm': arm, 'seed': seed, 'stage': 'targetquality', 'lr': .001, 'coverage': .5 if arm == 'C32' else 1.},
                'status': 'complete', 'target_status': 'attained', 'reason': '', 'steps_completed': end,
                'consumed_steps': end, 'accounting_complete': True, 'elapsed_seconds': 5., 'runtime_source': {},
                'manifest': {'compute_schedule': targetstudy.allocation(arm)['compute_schedule']},
                'last_checkpoint': {'step': end, 'path': 'selected', 'state_hash': 'hash'},
                'evaluations': [dict(step=s, split='monitor', loss=3. if i == 0 else 2., state_hash='hash',
                                     communication={'application_bytes': 100 if arm == 'C32' else 200, 'favorable_full_baseline_bytes': 190})
                                for i, s in enumerate(grid)],
                'communication': {'application_bytes': 120 if arm == 'C32' else 220, 'favorable_full_baseline_bytes': 210},
                'test_status': 'complete', 'test': {'loss': loss, 'complete_endpoint': True}}

    def test_gate_exact_first_crossing_and_censored_checkpoint_classification(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(targetstudy, 'DIRECTORY', Path(directory)), \
             patch.object(targetstudy, 'check_freeze', return_value={}):
            root = Path(directory); (root/'freeze.json').write_text('{}'); digest = sha256((root/'freeze.json').read_bytes()).hexdigest()
            row = self.stopped_row(); del row['test_status']; row['freeze_sha256'] = digest
            expected = {'id': row['id'], 'step': row['steps_completed'], 'checkpoint': 'selected', 'state_hash': 'hash', 'target_attained': True}
            gate = {'status': 'approved for once-only seen-holdout test', 'freeze_sha256': digest, 'selected_endpoints': [expected]}
            (root/'test_gate.json').write_text(json.dumps(gate)); targetstudy.check_test_selection(row)
            row['last_checkpoint']['step'] += 32
            with self.assertRaises(ValueError): targetstudy.check_test_selection(row)
            row['last_checkpoint']['step'] -= 32; row['test_status'] = 'failed'
            with self.assertRaises(ValueError): targetstudy.check_test_selection(row)
            del row['test_status']; row['target_status'] = 'right_censored'; row['evaluations'][-1]['loss'] = 3.
            with self.assertRaises(ValueError): targetstudy.check_test_selection(row)
            expected['target_attained'] = False; (root/'test_gate.json').write_text(json.dumps(gate))
            targetstudy.check_test_selection(row); self.assertIsNone(targetstudy.to_quality(row))

    def test_variable_step_final_test_routes_budget_and_never_completes_censored_target(self):
        from osp_training import final_test
        historical = budget.LEDGER.read_bytes()
        for attained in (True, False):
            with self.subTest(attained=attained), tempfile.TemporaryDirectory() as directory:
                root = Path(directory); reports = root/'results'; reports.mkdir(); path = reports/'fixture.json'
                row = self.stopped_row(); del row['test_status']; del row['test']; row['freeze_sha256'] = 'fixture'
                if not attained: row['target_status'] = 'right_censored'; row['evaluations'][-1]['loss'] = 3.
                path.write_text(json.dumps(row)); data = root/'.phase5/data'; data.mkdir(parents=True)
                (data/'test_manifest.json').write_text('{}')
                with (patch.object(targetstudy, 'DIRECTORY', root), patch.object(final_test, 'ROOT', root),
                      patch.object(targetstudy, 'check_test_selection', return_value={'runtime_source': {}}),
                      patch.object(final_test, 'provenance', return_value={}), patch.object(targetbudget, 'begin_test') as begin,
                      patch.object(targetbudget, 'finish') as finish, patch.object(final_test, 'finish', side_effect=AssertionError('old ledger')),
                      patch.object(final_test, 'Monitor') as monitor, patch.object(final_test, 'ProcessTraining') as process,
                      patch.object(final_test, 'communication', return_value={'application_bytes': 1})):
                    monitor.return_value.samples = []
                    train = process.return_value; train.step = row['last_checkpoint']['step']; train.state_hash.return_value = 'hash'
                    train.evaluate.return_value = {'loss': 2., 'target_count': 1281920}; train.inspect.return_value = {}
                    result = final_test.evaluate('fixture', target_quality=True)
                    self.assertEqual(result['test_status'], 'complete'); begin.assert_called_once_with('fixture'); finish.assert_called_once()
                    self.assertIs(monitor.call_args.kwargs['study_check'], targetbudget.check_time)
                    with self.assertRaisesRegex(ValueError, 'already attempted'): final_test.evaluate('fixture', target_quality=True)
                self.assertEqual(json.loads(path.read_text())['test']['complete_endpoint'], attained)
        self.assertEqual(budget.LEDGER.read_bytes(), historical)

    def test_analysis_keeps_pairs_and_requires_all_target_stops_and_quality(self):
        from osp_training.target_analysis import quality, byte_comparison
        rows = [self.stopped_row(arm, seed) for arm in ('C32', 'D8', 'D32') for seed in (4, 5, 6)]
        self.assertTrue(quality(rows, 'D32')['passes']); self.assertTrue(byte_comparison(rows)['passes'])
        self.assertNotIn('passes', byte_comparison(rows, completed_stop=True))
        missing = next(r for r in rows if r['config']['arm'] == 'D32' and r['config']['seed'] == 5)
        missing['target_status'] = 'right_censored'
        result = byte_comparison(rows)
        self.assertEqual([p['status'] for p in result['pairs']], ['complete', 'incomplete', 'complete'])
        self.assertEqual(quality(rows, 'D32')['status'], 'incomplete')
        missing['target_status'] = 'attained'; rows[0]['test']['loss'] = 2.1
        self.assertFalse(quality(rows, 'D32')['passes'])
        rows[0]['test']['loss'] = float('nan'); self.assertEqual(quality(rows, 'D32')['status'], 'incomplete')
        rows[0]['test']['loss'] = 2.; rows[0]['test_status'] = 'failed'
        self.assertEqual(quality(rows, 'D32')['status'], 'incomplete')

    def test_analysis_preserves_pre_report_kill_without_claiming_provenance(self):
        from osp_training import target_analysis
        with tempfile.TemporaryDirectory() as directory, patch.object(targetbudget, 'DIRECTORY', Path(directory)), \
             patch.object(targetbudget, 'LEDGER', Path(directory)/'ledger.json'), patch.object(targetbudget, 'PREPARATION_START', time.time()-1), \
             patch.object(targetstudy, 'check_freeze', return_value={}), patch.object(target_analysis, 'DIRECTORY', Path(directory)):
            root = Path(directory); (root/'freeze.json').write_text('{}')
            targetbudget.initialize(); attempt = targetstudy.reserve(self.config())
            with patch.object(targetbudget.os, 'kill', side_effect=ProcessLookupError): targetbudget.reconcile(attempt)
            frozen = {'runtime_source': {}, 'schedule_flop_budget': targetstudy.BUDGET, 'maximum_training_flops': 2*targetstudy.BUDGET}
            with patch.object(target_analysis, 'check_freeze', return_value=frozen):
                result = target_analysis.analyze()
                self.assertEqual(result['primary_screen'], 'incomplete')
                self.assertEqual(result['costs'][0]['consumed_steps'], 4088)
                self.assertIsNone(result['costs'][0]['training_flops'])
                path = root/'results'/f'{attempt}.json'; row = json.loads(path.read_text()); row['accounting_complete'] = True
                path.write_text(json.dumps(row))
                with self.assertRaises(ValueError): target_analysis.analyze()

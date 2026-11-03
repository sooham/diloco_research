import math
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch
from hashlib import sha256
from argparse import Namespace
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import torch
from osp_training.data import Stream
from osp_training.engine import Training
from osp_training.processes import ProcessTraining
from osp_training.engine import schedule
from osp_training.flopmatch import BUDGET, allocation
from osp_training import budget, flopmatch


class ComputeSchedule(unittest.TestCase):
    def test_full_diloco_schedule_exactly_preserved(self):
        for cost in (8741453056, 8737619776):
            for step in range(2048):
                self.assertEqual(schedule(.001, step), schedule(.001, step, {'budget': cost*2048, 'per_step': cost}))

    def test_full_round_budget_grid_and_no_cosine_restart(self):
        for arm, steps, rounds, cost in [('C8', 3032, 379, 5895915776), ('C32', 3008, 94, 5893272128)]:
            with self.subTest(arm=arm):
                cfg = allocation(arm)
                self.assertEqual((cfg['steps'], cfg['rounds'], cfg['compute_schedule']['per_step']), (steps, rounds, cost))
                self.assertLessEqual(steps*cost, BUDGET)
                self.assertGreater((steps+cfg['H'])*cost, BUDGET)
                grid = cfg['evaluation_steps']
                self.assertEqual(len(set(grid)), 17)
                self.assertEqual((grid[0], grid[-1]), (0, steps))
                for k, value in enumerate(grid):
                    self.assertEqual(value % cfg['H'], 0)
                    self.assertLessEqual(value*cost*16, k*BUDGET)
                    self.assertGreater((value+cfg['H'])*cost*16, k*BUDGET)
                rates = [schedule(.001, step, cfg['compute_schedule']) for step in range(steps)]
                warmup_end = math.ceil(BUDGET/(16*cost))
                self.assertTrue(all(a >= b for a, b in zip(rates[warmup_end:], rates[warmup_end+1:])))
                self.assertGreater(rates[2047], rates[-1])
                self.assertGreaterEqual(rates[-1], .0001)

    def test_malformed_schedule_fails_closed(self):
        for cfg in ({}, {'budget': 0, 'per_step': 1}, {'budget': 100, 'per_step': True}, {'budget': 100., 'per_step': 1}):
            with self.assertRaises(ValueError): schedule(.001, 0, cfg)

    def test_compute_schedule_native_ipc_and_checkpoint_parity(self):
        torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
        compute = {'budget': 64, 'per_step': 1}
        for arm in ('C8', 'C32'):
            with self.subTest(arm=arm), tempfile.TemporaryDirectory() as directory:
                cp = Path(directory)/'checkpoint'
                ref = Training('residual', arm, seed=11, compute_schedule=compute)
                stream = Stream('residual', 11)
                with ProcessTraining('residual', arm, seed=11, compute_schedule=compute, timeout=15) as train:
                    train.advance(); train.save(cp, {})
                    train.advance()
                    for _ in range(train.step): ref.advance(stream.next())
                    expected = train.state_hash()
                    self.assertEqual(expected, ref.state_hash())
                with ProcessTraining('residual', arm, seed=11, compute_schedule=compute, checkpoint=cp, timeout=15) as resumed:
                    resumed.advance(); self.assertEqual(resumed.state_hash(), expected)
                for altered in (None, {'budget': 65, 'per_step': 1}):
                    with self.assertRaisesRegex(ValueError, 'incompatible checkpoint'):
                        ProcessTraining('residual', arm, seed=11, compute_schedule=altered, checkpoint=cp)

    def test_six_allocations_failed_attempts_and_no_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'ledger.json'
            path.write_text(json.dumps({'version': 2, 'active_seconds_completed': 10, 'active_session_started': None,
                                        'attempts': [{'id': str(i), 'kind': 'lm', 'status': 'complete'} for i in range(34)]}))
            with patch.object(budget, 'LEDGER', path), patch.object(flopmatch, 'check_freeze', return_value={}):
                for seed, arm in flopmatch.ORDER:
                    cfg = dict(kind='lm', stage='flopmatch', arm=arm, seed=seed, lr=.001,
                               steps=allocation(arm)['steps'], coverage=.5, fixed=False, concurrent=False)
                    attempt = flopmatch.reserve(cfg)
                    budget.finish(attempt, {'status': 'failed', 'elapsed_seconds': 1., 'steps_completed': 0, 'consumed_steps': 8, 'reason': 'fixture'})
                    with self.assertRaises(ValueError): flopmatch.reserve(cfg)
                    with self.assertRaises(ValueError): budget.resume_attempt(attempt)
                self.assertEqual(len(json.loads(path.read_text())['attempts']), 40)
                with self.assertRaises(ValueError): flopmatch.reserve(cfg)

    def test_followup_hard_kill_charges_allocated_cap_and_preserves_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); path = root/'ledger.json'; out = root/'research/phase5_flops/results'
            out.mkdir(parents=True); report = out/'fixture.json'
            report.write_text(json.dumps({'accounting_complete': True}))
            path.write_text(json.dumps({'version': 2, 'active_seconds_completed': 1, 'active_session_started': None,
                'attempts': [{'id': 'fixture', 'phase': 5, 'addendum': 'flop_matched', 'kind': 'lm', 'steps': 3032,
                              'status': 'running', 'pid': 9999999, 'started_unix': time.time()-1}]}))
            with patch.object(budget, 'LEDGER', path), patch.object(budget, 'ROOT', root), patch('osp_training.budget.os.kill', side_effect=ProcessLookupError):
                result = budget.reconcile('fixture')
                self.assertEqual(result['consumed_steps'], 3032)
                self.assertFalse(json.loads(report.read_text())['accounting_complete'])

    def test_target_requires_consecutive_declared_grid_and_complete_accounting(self):
        grid = allocation('C32')['evaluation_steps']
        rows = [{'step': s, 'split': 'monitor', 'loss': 2.} for s in grid[:3]]
        run = {'config': {'arm': 'C32'}, 'status': 'complete', 'accounting_complete': True, 'evaluations': rows}
        self.assertEqual(flopmatch.to_quality(run)['step'], grid[1])
        rows[0]['loss'] = 3.
        self.assertEqual(flopmatch.to_quality(run)['step'], grid[2])
        rows[1]['step'] += 32
        with self.assertRaises(ValueError): flopmatch.to_quality(run)
        rows[1]['step'] -= 32; run['accounting_complete'] = False
        self.assertIsNone(flopmatch.to_quality(run))

    def test_freeze_rejects_analysis_or_source_mutation(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(flopmatch, 'DIRECTORY', Path(directory)):
            frozen = flopmatch.freeze(); path = Path(directory)/'freeze.json'
            with self.assertRaises(ValueError): flopmatch.check_freeze()
            frozen['status'] = 'approved'; path.write_text(json.dumps(frozen))
            flopmatch.check_freeze()
            frozen['analysis']['quality_margin'] = .03
            # Reload independent expected constants: the returned freeze must not alias them.
            path.write_text(json.dumps(frozen))
            with self.assertRaises(ValueError): flopmatch.check_freeze()
            frozen['analysis']['quality_margin'] = .02; frozen['runtime_source']['python'] = 'changed'
            path.write_text(json.dumps(frozen))
            with self.assertRaises(ValueError): flopmatch.check_freeze()

    def test_test_gate_binds_exact_untested_endpoint(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(flopmatch, 'DIRECTORY', Path(directory)), patch.object(flopmatch, 'check_freeze', return_value={}):
            root = Path(directory); (root/'freeze.json').write_text('{}')
            digest = sha256((root/'freeze.json').read_bytes()).hexdigest()
            row = {'id': 'fixture', 'config': {'arm': 'C32', 'stage': 'flopmatch'}, 'status': 'complete',
                   'accounting_complete': True, 'freeze_sha256': digest, 'steps_completed': 3008,
                   'manifest': {'compute_schedule': allocation('C32')['compute_schedule']},
                   'last_checkpoint': {'step': 3008, 'path': 'selected', 'state_hash': 'hash'}}
            with self.assertRaises(FileNotFoundError): flopmatch.check_test_selection(row)
            gate = {'status': 'approved for once-only exploratory test', 'freeze_sha256': digest,
                    'selected_endpoints': [{'id': 'fixture', 'step': 3008, 'checkpoint': 'selected', 'state_hash': 'hash'}]}
            (root/'test_gate.json').write_text(json.dumps(gate)); flopmatch.check_test_selection(row)
            for change in ({'test_status': 'failed'}, {'steps_completed': 2048}, {'accounting_complete': False}):
                with self.assertRaises(ValueError): flopmatch.check_test_selection(dict(row, **change))
            row['last_checkpoint']['state_hash'] = 'other'
            with self.assertRaises(ValueError): flopmatch.check_test_selection(row)

    def test_analysis_keeps_later_pairs_after_censored_seed(self):
        from osp_training.flopmatch_analysis import byte_screen, quality
        rows = []
        for arm in ('C8', 'D8', 'D32'):
            for seed in (1, 2, 3):
                combined = arm == 'C8'; grid = allocation(arm)['evaluation_steps'] if combined else [0, 128]
                rows.append({'config': {'arm': arm, 'seed': seed}, 'addendum': 'flop_matched' if combined else None,
                             'status': 'complete', 'accounting_complete': True, 'steps_completed': 3032 if combined else 2048,
                             'test_status': 'complete', 'test': {'complete_endpoint': True, 'loss': 2.},
                             'evaluations': [{'step': s, 'split': 'monitor', 'loss': 2., 'communication': {
                                 'application_bytes': 100 if combined else 200, 'favorable_full_baseline_bytes': 150}}
                                 for s in grid[:2]]})
        self.assertTrue(quality(rows, 'C8', 'D8')['passes'])
        next(r for r in rows if r['config'] == {'arm': 'D32', 'seed': 2})['evaluations'][-1]['loss'] = 3.
        result = byte_screen(rows, 'C8')
        self.assertEqual(result['status'], 'incomplete')
        self.assertEqual([p['status'] for p in result['pairs']], ['complete', 'incomplete', 'complete'])
        rows[0]['test_status'] = 'failed'
        self.assertEqual(quality(rows, 'C8', 'D8')['status'], 'incomplete')
        rows[0]['test_status'] = 'complete'; rows[0]['test']['loss'] = float('nan')
        self.assertEqual(quality(rows, 'C8', 'D8')['status'], 'incomplete')

    def test_runner_partial_round_is_charged_and_incomplete(self):
        from osp_training import phase5
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); reports = root/'research/phase5_flops'; reports.mkdir(parents=True)
            (reports/'freeze.json').write_text('{}')
            data = root/'.phase4/data'; data.mkdir(parents=True); (data/'manifest.json').write_text('{"hash":"data"}')
            args = Namespace(arm='C8', stage='flopmatch', seed=1, steps=3032, lr=.001, coverage=.5,
                             concurrent=False, resume_id=None)
            plan = allocation('C8')
            stats = {'application_bytes': 1, 'by_category': {}, 'payload_by_category': {}, 'messages_by_category': {}}
            with (patch.object(phase5, 'ROOT', root), patch.object(flopmatch, 'DIRECTORY', reports),
                  patch.object(flopmatch, 'allocation', return_value=plan),
                  patch.object(flopmatch, 'reserve', return_value='fixture'), patch.object(phase5, 'finish') as finish,
                  patch.object(phase5, 'provenance', return_value={'sources': {}}),
                  patch.object(phase5.subprocess, 'check_output', return_value='revision'),
                  patch.object(phase5, 'Monitor') as monitor, patch.object(phase5, 'ProcessTraining') as process,
                  patch.object(phase5, 'communication', return_value=stats), patch.object(phase5, 'flops', return_value=5895915776),
                  patch.object(phase5.torch, 'set_num_interop_threads'), redirect_stdout(StringIO()), redirect_stderr(StringIO())):
                monitor.return_value.guard.samples = [{'rss_bytes': 1}]
                monitor.return_value.samples = []; monitor.return_value.error = None
                train = process.return_value; train.cfg = {'H': 8, 'data_hash': 'data', 'shapes': {'x': [1]}, 'holders': {'x': [0]},
                                                           'training_payload_bytes_per_round': 0}
                train.step = train.round = 0; train.snapshot_count = 1
                train.evaluate.return_value = {'step': 0, 'split': 'monitor', 'loss': 3., 'evaluation_seconds': 0., 'target_count': 131072}
                train.inspect.return_value = {}; train.state_hash.return_value = 'hash'
                train.advance.side_effect = MemoryError('fixture pressure stop')
                self.assertEqual(phase5.run(args, flop_matched=True), 1)
                train.close.assert_called_once_with(abort=True); finish.assert_called_once()
                self.assertEqual(process.call_args.kwargs['compute_schedule'], allocation('C8')['compute_schedule'])
            row = json.loads((reports/'results/fixture.json').read_text())
            self.assertEqual((row['status'], row['steps_completed'], row['consumed_steps']), ('censored', 0, 8))
            self.assertFalse(row['accounting_complete'])

    def test_test_resource_failure_is_once_only_and_never_complete(self):
        from osp_training import final_test
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); reports = root/'results'; reports.mkdir()
            path = reports/'fixture.json'
            row = {'config': {'arm': 'C8', 'stage': 'flopmatch'}, 'runtime_source': {}, 'status': 'complete',
                   'last_checkpoint': {'step': 3032}, 'elapsed_seconds': 5}
            path.write_text(json.dumps(row)); data = root/'.phase5/data'; data.mkdir(parents=True)
            (data/'test_manifest.json').write_text('{}')
            with (patch.object(flopmatch, 'DIRECTORY', root), patch.object(final_test, 'ROOT', root),
                  patch.object(flopmatch, 'check_test_selection', return_value={'runtime_source': {}}),
                  patch.object(final_test, 'provenance', return_value={}), patch.object(final_test, 'finish'),
                  patch.object(final_test, 'Monitor', side_effect=MemoryError('fixture pressure')), patch.object(final_test, 'ProcessTraining') as process):
                result = final_test.evaluate('fixture', flop_matched=True)
                self.assertEqual(result['test_status'], 'failed'); process.assert_not_called()
                with self.assertRaisesRegex(ValueError, 'already attempted'): final_test.evaluate('fixture', flop_matched=True)
            self.assertNotIn('test', json.loads(path.read_text()))

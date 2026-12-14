"""Offline study tests. No models, data downloads, GPU queries or optimizer updates."""
from copy import deepcopy
import math
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from osp_gpu.checkpoint import read_record, restore_worker, save_worker, verify_holders
from osp_gpu.diagnostics import summarize
from osp_gpu.metrics import training_flops, training_flops_per_step
from osp_gpu.run import resolve
from osp_gpu.stress import analysis
from osp_gpu.stress.data import import_prefix
from osp_gpu.stress.operations import allocation, checked_report
from osp_gpu.stress.plan import P, build, confirmation, digest, freeze, generate, read
from osp_gpu.stress.study import Study
from osp_gpu.utils import file_hash, write


def evidence(spec, start=1600):
    cfg = resolve(spec)[1]
    cfg['data_hash'] = 'fake'
    q = spec['run']['quality_target']
    steps = min(start+200, spec['run']['steps']) if q else spec['run']['steps']
    memory = {'worker-0': {'cuda_peak_allocated': 1024}}
    evaluations = []
    for step in range(0, steps+1, 200):
        monitor = (step//200+1)*cfg['nccl_monitor_operand_bytes_per_evaluation']
        train = (step//cfg['H'])*cfg['nccl_training_operand_bytes_per_round']
        frames = (step//200+1)*256
        counters = dict(nccl_monitor_operand_bytes=monitor, nccl_training_operand_bytes=train,
                        nccl_collective_operand_bytes=train+monitor, nccl_collective_calls=1,
                        nccl_size_histogram={str(train+monitor): 1},
                        socket_application_bytes=frames, by_category={'snapshot_evaluation': frames})
        loss = 2 if step >= start else 4
        evaluations.append(dict(step=step, loss=loss, perplexity=math.exp(loss), split='monitor',
                                target_unit='token', target_count=524288, elapsed_run_seconds=step+1,
                                communication=counters, estimated_training_flops=training_flops(cfg, step),
                                estimated_evaluation_flops=100,
                                resources=memory))
    return dict(config=cfg, evaluations=evaluations, steps=steps, round=steps//cfg['H'],
                status='complete', communication_is_lower_bound=False, communication=counters,
                quality_target_attained=bool(q and start+200 <= steps), resources=memory,
                wall_seconds=steps+5, binding=digest(dict(config=cfg, spec=spec)))


class Matrix(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.specs, cls.plan = build(Path('/not-used'))

    def test_matrix(self):
        self.assertEqual(len(self.plan['screens']), 20)
        self.assertEqual(sum(P['minutes'].values()), 1359)
        self.assertEqual(len(self.plan['probes']), 8)
        self.assertEqual(len(self.specs), 32)
        self.assertEqual(len({digest(s['dataset']) for s in self.specs.values()}), 1)
        self.assertEqual(sum(self.plan['checkpoint_bytes'].values())//2**30, 257)
        for stage, count, width, last in [('B', 11, 896, 4200), ('C', 9, 1536, 4400)]:
            ref = resolve(self.specs[stage+'2'])[1]
            for i in range(1, count+1):
                spec, cfg, _ = resolve(self.specs[stage + str(i)])
                self.assertEqual(cfg['model']['n_embd'], width)
                self.assertEqual(cfg['P'], 151181184 if stage == 'B' else 388929024)
                self.assertEqual(cfg['microbatch_size'], 16 if stage == 'B' else 8)
                self.assertEqual(cfg['batch_size'] * cfg['num_workers'] * cfg['model']['block_size'], 65536)
                self.assertEqual(cfg['evaluation_segments']*cfg['model']['block_size'], 524288)
                self.assertEqual(cfg['seed'], 101)
                self.assertEqual(cfg['compute_schedule'], {'per_step': training_flops_per_step(cfg),
                                                           'budget': 88000 * training_flops_per_step(ref)})
                self.assertIsNone(spec['run']['quality_target'])
                self.assertFalse(spec['run']['allow_data_reuse'])
                self.assertEqual(spec['run']['evaluation_interval'], 200)
                self.assertEqual(spec['run']['steps'], ([2400, 3200, last][(i-1)//3] if i <= 9 else 2400))
                self.assertEqual(cfg['H'], (50, 100, 200)[(i-1)%3] if i <= 9 else 1)
                self.assertEqual(cfg['coverage'], (1., .75, .5)[(i-1)//3] if i <= 9 else (1 if i == 10 else .5))
                self.assertEqual(cfg['checkpoint_layout'], 'weights')
                self.assertTrue(cfg.get('compile_local') or (cfg['compile_ddp'] and cfg['fused_ce']))
                if cfg['coverage'] == .5:
                    self.assertEqual(cfg['block_holders'], self.specs['B11']['experiment']['assignment']['block_holders'])
        self.assertEqual(self.specs['B10']['execution']['gradient_backend'], 'ddp')
        self.assertEqual(self.specs['B11']['experiment']['arm'], 'O')

    def test_confirmation(self):
        for stage in 'BC':
            for index in range(4, 10):
                jobs = confirmation(self.specs, self.plan, stage, stage+str(index), 3.2)
                self.assertEqual(len(jobs), 12)
                for seed in (202, 303, 404):
                    names = [k for k in jobs if k.startswith(f'D-{stage}-{seed}-')]
                    self.assertEqual([k.split('-')[-1] for k in names],
                        [stage+str(index) if s == 'selected' else s for s in self.plan['order'][f'{stage}-{seed}']])
                    for name in names:
                        spec = jobs[name]
                        self.assertEqual(spec['training']['seed'], seed)
                        self.assertEqual(spec['run']['quality_target'], 3.2)
                        self.assertEqual(spec['execution']['checkpoint_layout'], 'shared')
                        self.assertEqual(spec['experiment'], self.specs[name.split('-')[-1]]['experiment'])
        self.assertEqual(confirmation(self.specs, self.plan, 'B', None, 1.), {})

    def test_calibration_selection_and_counterfactuals(self):
        reports = {k: evidence(self.specs[k]) for k in self.plan['screens'] if k.startswith('B')}
        reports['B1']['evaluations'][8]['loss'] = 3.
        q = analysis.calibrate('B', reports)['q']
        self.assertEqual(q, 2.02)
        winner = analysis.select('B', reports, q)['winner']
        self.assertEqual(winner, 'B9')
        self.assertIsNone(analysis.select('B', reports, 1)['winner'])
        screen = analysis.screening('B', reports, q)
        for interval, expected in [(200, 1800), (400, 2000), (800, 2400)]:
            self.assertEqual(screen['to_q'][interval]['to_q']['B9']['step'], expected)
        self.assertEqual(screen['iso']['flops'][-1]['arms']['B1']['step'], 2400)
        self.assertEqual(screen['iso']['tokens'][-1]['arms']['B9']['step'], 2400)
        censored = analysis.curve(reports['B9'], 400)[5]
        self.assertEqual(censored['socket'], 6*256)
        self.assertEqual(censored['monitoring'], 6*self.plan['screens']['B9']['modeled_per_monitor'])
        with self.assertRaises(KeyError):
            analysis.calibrate('B', {'B1': reports['B1']})

    def test_complete_reference_and_quality_gates(self):
        jobs = confirmation(self.specs, self.plan, 'B', 'B9', 2.02)
        reports = {k: evidence(v, 800 if k.endswith('B9') else 1600) for k, v in jobs.items()}
        losses = dict.fromkeys(jobs, 2.)
        def result():
            return analysis.decisions('B', 'B9', 2.02, reports, losses)
        self.assertEqual(result()['status'], 'pass')
        losses['D-B-202-B9'] = 2.05
        self.assertEqual(result()['status'], 'screen failed')
        reports['D-B-303-B9'] = evidence(jobs['D-B-303-B9'], 4600)
        self.assertEqual(result()['status'], 'combined missed target within cap')
        reports['D-B-303-B9'] = evidence(jobs['D-B-303-B9'], 800)
        del reports['D-B-303-B3']
        self.assertEqual(result()['status'], 'incomplete')
        self.assertTrue(result()['seeds'][303]['ratios_vs_available'])
        self.assertAlmostEqual(analysis.paired([0., .01, .02])['upper'], .01+1.8856*.01/math.sqrt(3))

    def test_artifact_mismatch_and_no_launch(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            specs, plan = generate(root)
            generate(root, check=True)
            self.assertFalse((root / 'c4').exists())
            self.assertFalse((root / 'clock.json').exists())
            with patch('osp_gpu.stress.study.launch', side_effect=AssertionError('unexpected launch')):
                study = Study(root, specs, plan)
                with self.assertRaises(ValueError):
                    study.screen('B')
                with self.assertRaises(ValueError):
                    study.confirm('B')
                with self.assertRaises(ValueError):
                    study.holdouts()
            write(root / 'plans/B1.json', specs['B2'])
            with self.assertRaises(ValueError):
                generate(root, check=True)
            with self.assertRaises(ValueError):
                freeze(root / 'plans/B1.json', specs['B1'])

    def test_counter_check_and_report_integrity(self):
        spec = self.specs['B7']
        report = evidence(spec)
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / 'runs/B7'
            path = folder / 'checkpoint-4200/complete.json'
            write(path, dict(config=report['config'], step=4200, files={f'worker-{i}.pt': {} for i in range(4)}))
            report.update(checkpoint='checkpoint-4200', checkpoint_manifest_hash=file_hash(path))
            write(folder / 'run.json', spec)
            write(folder / 'report.json', report)
            write(folder / 'ledger.json', dict(spec=spec, binding=report['binding'], status='complete',
                  seconds=120, report_hash=file_hash(folder / 'report.json')))
            report['data_verification_seconds'] = 1
            write(folder / 'report.json', report)
            with self.assertRaises(ValueError):
                checked_report(Path(d), 'B7', spec, 'fake')
            ledger = read(folder / 'ledger.json')
            write(folder / 'ledger.json', dict(ledger, report_hash=file_hash(folder / 'report.json')))
            self.assertEqual(checked_report(Path(d), 'B7', spec, 'fake')['wall_seconds'], 121)
            report['communication']['nccl_monitor_operand_bytes'] -= 1
            with self.assertRaises(ValueError):
                analysis.reconcile(report['config'], report['communication'], report['round'], 22)


class Operations(unittest.TestCase):
    @patch('builtins.print')
    def test_no_retry_and_deadline(self, _print):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            now = time.time()
            write(root / 'clock.json', dict(started=now, deadline=now+60))
            with allocation(root, 'a', 'trial', 10):
                pass
            with self.assertRaises(ValueError), allocation(root, 'a', 'trial', 10):
                pass
            write(root / 'clock.json', dict(started=now-60, deadline=now-1))
            with self.assertRaises(TimeoutError), allocation(root, 'a', 'other', 10):
                pass

    def test_bounded_import_does_not_touch_source(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            target = root / 'out'
            source = root / 'full'
            dataset = dict(revision='pinned', splits=dict(train=dict(files=['a', 'b'])))
            state = dict(dataset_config=dataset, resolved_revision='pinned', source_files={})
            write(source / '.preparation.json', state)
            (source / 'tokenizer.model').write_bytes(b'test')
            shard = source / 'train-00000.bin'
            shard.write_bytes(b'test')
            record = dict(binding=digest(state), part=dict(path=shard.name, sha256=file_hash(shard)))
            path = source / '.train-00000.bin.json'
            write(path, dict(record, hash=digest(record)))
            before = file_hash(path)
            subset = deepcopy(dataset)
            subset['splits']['train']['files'].pop()
            import_prefix(source, target, subset)
            self.assertEqual(file_hash(path), before)
            self.assertNotEqual(shard.stat().st_ino, (target/shard.name).stat().st_ino)
            self.assertEqual(read(target / '.preparation.json')['dataset_config'], subset)

    def test_scalar_diagnostics(self):
        workers = {str(rank): dict(losses={'mean': 1.}, diagnostics=dict(wait_seconds=rank, clips=2,
                   norms={'embedding': dict(delta=1., mean_delta=0., momentum=1., update=0., reference=2.)}))
                   for rank in range(2)}
        summary = summarize(workers, 4, 3, 1, 60, .1)
        self.assertEqual(summary['blocks']['embedding']['norm_weighted_pair_cosine'], -1)
        self.assertEqual(summary['clipped_fraction'], .5)

    def test_shared_storage_with_synthetic_tensors(self):
        cfg = dict(holders={'w': [0, 1]}, checkpoint_layout='shared', local_updates=True)
        with tempfile.TemporaryDirectory() as d, patch('osp_gpu.checkpoint.validate'), \
                patch('osp_gpu.checkpoint.validate_optimizer'):
            states = {}
            for rank in (0, 1):
                worker = SimpleNamespace(cfg=cfg, worker_id=rank, device='cpu', clipped=0,
                    params={'w': torch.ones(2)}, b={'w': torch.ones(2)*2}, x={'w': torch.ones(2)}, opt=Mock())
                worker.opt.state_dict.return_value = {'rank': rank}
                worker.opt.state = {}
                states[f'worker-{rank}'] = save_worker(worker, 1, d)
            verify_holders(cfg, states)
            worker.params['w'].zero_()
            worker.x['w'].zero_()
            restore_worker(worker, 1, d)
            self.assertEqual(worker.params['w'].tolist(), [1, 1])
            self.assertEqual(worker.x['w'].tolist(), [1, 1])
            worker.opt.load_state_dict.assert_called_once_with({'rank': 1})
            states['worker-1']['state_hash']['w']['w'] = 'changed'
            with self.assertRaises(ValueError):
                verify_holders(cfg, states)
            with self.assertRaises(ValueError):
                read_record(d, dict(checkpoint_layout='weights'))


class Workflow(unittest.TestCase):
    """Drive the actual freeze, selection and analysis functions on invented records."""

    @patch('builtins.print')
    def test_offline_handoff(self, _print):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            specs, plan = generate(root)
            study = Study(root, specs, plan)
            manifest = {'splits': {'holdout': {'bytes': 2**21, 'tokens': 2**20}}}
            manifest['hash'] = digest(manifest)
            write(root / 'c4/manifest.json', manifest)
            now = time.time()
            write(root / 'clock.json', dict(matrix=digest(plan), started=now, deadline=now+1000))
            write(study.attempt('prepare'), dict(status='complete', bucket='prepare'))
            write(study.gates / 'data.json', dict(hash=manifest['hash']))

            def fake_record(name, spec):
                report = evidence(spec, 800 if name.startswith('D-') and name.endswith('9') else 1600)
                cfg = report['config']
                cfg['data_hash'] = manifest['hash']
                report['binding'] = digest(dict(spec=spec, config=cfg))
                path = study.runs / name
                checkpoint = 'checkpoint-' + str(report['steps'])
                folder = path / checkpoint
                folder.mkdir(parents=True)
                files = {}
                for rank in range(4):
                    f = folder / f'worker-{rank}.pt'
                    f.write_bytes(b'synthetic placeholder')
                    files[f.name] = dict(hash=file_hash(f))
                write(folder / 'complete.json', dict(format=4, config=cfg, files=files,
                      step=report['steps'], round=report['round'], snapshot_count=1))
                report.update(data_verification_seconds=1, checkpoint=checkpoint,
                              checkpoint_manifest_hash=file_hash(folder / 'complete.json'))
                write(path / 'run.json', spec)
                write(path / 'report.json', report)
                write(path / 'rounds.jsonl', {})
                checksum = file_hash(path / 'report.json')
                write(path / 'ledger.json', dict(format=4, status='complete', spec=spec,
                      binding=report['binding'], report_hash=checksum, seconds=report['steps']+4))
                write(study.attempt(name), dict(status='complete', bucket='b', report=checksum,
                      rounds=file_hash(path / 'rounds.jsonl')))

            for stage in ('B', 'C'):
                names = study.screens(stage)
                for name in names[:3]:
                    fake_record(name, specs[name])
                self.assertEqual(study.target(stage, create=True), 2.02)
                for name in names[3:]:
                    fake_record(name, specs[name])
            choices, jobs = study.selections(create=True)
            self.assertEqual([s['winner'] for s in choices.values()], ['B9', 'C9'])
            self.assertEqual(len(jobs), 24)
            with self.assertRaises(ValueError):
                study.select_holdouts()
            for name, spec in jobs.items():
                fake_record(name, spec)
            study.select_holdouts()
            self.assertEqual(len(read(study.gates / 'holdouts.json')), 24)
            self.assertFalse(list(study.runs.glob('*/holdout/attempt')))
            study.analyze()
            self.assertEqual(read(root / 'analysis.json')['C']['status'], 'incomplete')
            for name in jobs:
                path = study.runs / name / 'holdout'
                selection = read(path / 'selection.json')
                result = path / 'attempt/report.json'
                write(result, dict(status='complete', state_unchanged=True, selection=selection,
                      metrics=dict(loss=2., target_count=524288, split='holdout')))
                write(path / 'attempt/ledger.json', dict(status='complete', binding=selection['hash'],
                      report_hash=file_hash(result)))
                write(study.attempt('holdout-'+name), dict(bucket='holdout', status='complete',
                      report=file_hash(result)))
            study.export()
            self.assertTrue((root / 'evidence.tar.gz').is_file())
            results = read(root / 'analysis.json')
            self.assertEqual([results[k]['status'] for k in 'BC'], ['pass', 'pass'])

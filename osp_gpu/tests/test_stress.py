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
from osp_gpu.metrics import evaluation_flops, training_flops, training_transfer_bytes
from osp_gpu.optim import schedule
from osp_gpu.run import resolve
from osp_gpu.stress import analysis
from osp_gpu.stress.data import import_prefix
from osp_gpu.stress.operations import allocation, checked_report, check_monitor, check_training_cost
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
    missing = [i for i, ranks in enumerate(cfg['block_holders']) if 0 not in ranks]
    targets = cfg['evaluation_segments'] * cfg['model']['block_size']
    reconstruction = (dict(monitor_rank=0, device=cfg['devices'][0], monitor_missing_blocks=missing,
                           diagnostic_target_count=targets) if missing else {})
    for step in range(0, steps+1, 200):
        monitor = (step//200+1)*cfg['nccl_monitor_operand_bytes_per_evaluation']
        calls = 2 * (step//200+1) * sum(0 not in ranks for ranks in cfg['holders'].values())
        train = (step//cfg['H'])*cfg['nccl_training_operand_bytes_per_round']
        frames = (step//200+1)*256
        counters = dict(nccl_monitor_operand_bytes=monitor, nccl_training_operand_bytes=train,
                        nccl_monitor_calls=calls, nccl_monitor_send_bytes=monitor//2, nccl_monitor_receive_bytes=monitor//2,
                        nccl_collective_operand_bytes=train+monitor, nccl_collective_calls=1,
                        nccl_size_histogram={str(train+monitor): 1},
                        socket_application_bytes=frames, by_category={'snapshot_evaluation': frames})
        loss = 2 if step >= start else 4
        evaluations.append(dict(step=step, loss=loss, perplexity=math.exp(loss), split='monitor',
                                target_unit='token', target_count=targets, elapsed_run_seconds=step+1,
                                communication=counters, estimated_training_flops=training_flops(cfg, step),
                                training_targets=step*65536,
                                modeled_training_transfer_bytes=training_transfer_bytes(cfg, step),
                                estimated_evaluation_flops=evaluation_flops(cfg, targets),
                                resources=memory, **reconstruction))
    return dict(config=cfg, evaluations=evaluations, steps=steps, round=steps//cfg['H'],
                status='complete', communication_is_lower_bound=False, communication=counters,
                estimated_training_flops=training_flops(cfg, steps), training_targets=steps*65536,
                modeled_training_transfer_bytes=training_transfer_bytes(cfg, steps),
                quality_target_attained=bool(q and start+200 <= steps), resources=memory,
                wall_seconds=steps+5, binding=digest(dict(config=cfg, spec=spec)))


class Matrix(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.specs, cls.plan = build(Path('/not-used'))

    def test_schedule(self):
        for name, spec in self.specs.items():
            with self.subTest(name=name):
                cfg = resolve(spec)[1]
                self.assertIsNone(cfg['compute_schedule'])
                self.assertEqual(cfg['lr_schedule']['type'], 'constant')
                self.assertEqual(cfg['lr_schedule']['warmup_steps'], 1000)
                self.assertEqual(cfg['grad_clip_norm'], 1.0)
                self.assertEqual(cfg['optimizer']['betas'], [.9, .95])
                for update in (1, 500, 999, 1000, 1001, 2400, 4400, 88000):
                    actual = schedule(cfg['lr'], update-1, cfg['compute_schedule'], cfg['lr_schedule'])
                    self.assertAlmostEqual(actual, .0004 * min(update/1000, 1), places=15)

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
                self.assertIsNone(spec['run']['quality_target'])
                self.assertFalse(spec['run']['allow_data_reuse'])
                self.assertEqual(spec['run']['evaluation_interval'], 200)
                self.assertEqual(spec['run']['steps'], ([2400, 3200, last][(i-1)//3] if i <= 9 else 2400))
                self.assertEqual(cfg['H'], (50, 100, 200)[(i-1)%3] if i <= 9 else 1)
                self.assertEqual(cfg['coverage'], (1., .75, .5)[(i-1)//3] if i <= 9 else (1 if i == 10 else .5))
                profile = self.plan['screens'][stage + str(i)]
                monitor = sum(4 * math.prod(cfg['shapes'][k]) for k, ranks in cfg['holders'].items()
                              if 0 not in ranks)
                self.assertEqual(profile['modeled_per_monitor'], monitor)
                self.assertEqual(profile['operands_per_monitor'], monitor * 2)
                self.assertEqual(profile['training_bytes'], profile['rounds'] * profile['modeled_per_sync'])
                self.assertEqual(profile['training_operands'], profile['rounds'] * profile['operands_per_sync'])
                self.assertEqual(profile['tokens_per_step'], 65536)
                self.assertEqual(profile['evaluation_tokens_per_monitor'], 524288)
                self.assertEqual(profile['evaluation_flops_per_monitor'], evaluation_flops(ref, 524288))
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
        self.assertEqual(set(screen['iso']), {'flops', 'tokens', 'training', 'operands_training'})
        for field in ('total', 'seconds', 'evaluation_flops', 'evaluation_tokens', 'operands_plus_socket'):
            with self.assertRaises(ValueError):
                analysis.within(screen['curves']['B9'], field, 9999)
        censored = analysis.curve(reports['B9'], 400)[5]
        self.assertEqual(censored['socket'], 6*256)
        self.assertEqual(censored['monitoring'], 6*self.plan['screens']['B9']['modeled_per_monitor'])
        self.assertEqual(censored['evaluation_tokens'], 6*524288)
        self.assertEqual(censored['diagnostic_tokens'], 6*524288)
        self.assertEqual(censored['training'], screen['curves']['B9'][10]['training'])
        with self.assertRaises(KeyError):
            analysis.calibrate('B', {'B1': reports['B1']})

    def test_training_decisions_ignore_all_observation_costs(self):
        reports = {k: evidence(self.specs[k]) for k in self.plan['screens'] if k.startswith('B')}
        initial = analysis.select('B', reports, 2.02)
        iso = analysis.screening('B', reports, 2.02)
        first = iso['curves']['B9'][0]
        self.assertGreater(first['monitoring'], 0)
        self.assertEqual((first['training'], first['flops'], first['tokens']), (0, 0, 0))
        for e in reports['B9']['evaluations']:
            e['communication']['socket_application_bytes'] += 10**12
            e['communication']['by_category']['snapshot_evaluation'] += 10**12
            e['estimated_evaluation_flops'] *= 10
            e['target_count'] *= 10
            e['elapsed_run_seconds'] *= 1000
            e['resources']['worker-0']['cuda_peak_allocated'] *= 2
        changed = analysis.screening('B', reports, 2.02)
        self.assertEqual(analysis.select('B', reports, 2.02), initial)
        self.assertEqual(changed['iso'], iso['iso'])
        self.assertEqual(changed['to_q'], iso['to_q'])
        self.assertNotEqual(changed['curves']['B9'], iso['curves']['B9'])
        self.assertEqual(changed['to_q'][200]['to_q']['B9']['ratio_vs_available'],
                         self.plan['screens']['B9']['modeled_per_sync'] /
                         self.plan['screens']['B3']['modeled_per_sync'])

    def test_training_and_reconstruction_counter_integrity(self):
        sample = evidence(self.specs['B11'])
        point = sample['evaluations'][-1]
        cfg = sample['config']
        check_monitor(cfg, point)
        check_training_cost(cfg, point, point['step'])
        for key in ('estimated_training_flops', 'training_targets', 'modeled_training_transfer_bytes'):
            with self.assertRaises(ValueError):
                check_training_cost(cfg, {**point, key: point[key] + 1}, point['step'])
        with self.assertRaises(ValueError):
            check_monitor(cfg, dict(point, monitor_missing_blocks=[]))
        for key in ('nccl_monitor_send_bytes', 'nccl_monitor_receive_bytes', 'nccl_monitor_calls'):
            with self.assertRaises(ValueError):
                analysis.reconcile(cfg, {**point['communication'], key: 0}, point['step'], 13)

    def test_training_ranking_can_reverse_monitor_inclusive_ranking(self):
        # Two real grid positions where reconstruction cost could flip the choice.
        reports = {'B'+str(i): evidence(self.specs['B'+str(i)], {6: 2000, 9: 3000}.get(i, 5000))
                   for i in range(4, 10)}
        a, b = [analysis.hit(analysis.curve(reports[k]), 2.02) for k in ('B6', 'B9')]
        self.assertLess(b['training'], a['training'])
        self.assertGreater(b['training'] + b['monitoring'], a['training'] + a['monitoring'])
        choice = analysis.select('B', reports, 2.02)
        self.assertEqual(choice['winner'], 'B9')
        self.assertEqual(choice['selection_order'], ['training', 'flops', 'tokens', 'slot'])
        self.assertTrue({'total', 'seconds', 'peak', 'monitoring'}.isdisjoint(choice['candidates']['B9']))

    def test_complete_reference_and_quality_gates(self):
        jobs = confirmation(self.specs, self.plan, 'B', 'B9', 2.02)
        reports = {k: evidence(v, 800 if k.endswith('B9') else 1600) for k, v in jobs.items()}
        losses = dict.fromkeys(jobs, 2.)
        def result():
            return analysis.decisions('B', 'B9', 2.02, reports, losses)
        self.assertEqual(result()['status'], 'pass')
        self.assertEqual(set(result()['medians']), {'training', 'flops', 'tokens'})
        for name, report in reports.items():
            if name.endswith('B9'):
                report['wall_seconds'] *= 10
                report['resources']['worker-0']['cuda_peak_allocated'] *= 100
                report['communication']['socket_application_bytes'] += 10**12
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
            write(root / 'clock.json', dict(started=now, deadline=now+60,
                                             consumed_seconds={'a': P['minutes']['a']*60}))
            with self.assertRaises(TimeoutError), allocation(root, 'a', 'replacement', 10):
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

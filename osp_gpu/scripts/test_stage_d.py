"""CPU-only integration checks with synthetic logs and tiny placeholder files."""
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from uuid import UUID

from .. import final_evaluation
from ..metrics import evaluation_flops
from ..stress.plan import GPU, P, build, config_digest, confirmation, digest, freeze, read
from ..stress.study import Study
from ..tensorboard_logging import TensorBoard, event_directory
from ..tests.test_stress import evidence
from ..utils import canonical, file_hash, write
from . import stage_d_arm
from .stage_d_evidence import copy_holdout, copy_slot, copy_training_logs, verify_logging


class Confirmation(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.out = self.root / 'out'
        specs, plan = build(self.root)
        self.study = Study(self.root, specs, plan)
        self.jobs = confirmation(specs, plan, 'B', 'B9', 2.02)
        self.slot = 'D-B-202-B9'
        self.spec = self.jobs[self.slot]
        self.run = self.study.runs / self.slot
        self.ids = [f'GPU-{UUID(int=i)}' for i in range(1, 5)]
        self.hardware = {'devices': '\n'.join(self.ids)}
        self.manifest = {'splits': {'holdout': {'tokens': 1000000, 'bytes': 2000000}}}
        self.manifest['hash'] = digest(self.manifest)
        write(self.root / 'c4/manifest.json', self.manifest)
        write(self.root / 'clock.json', dict(matrix=digest(plan)))
        freeze(self.root / 'plans/matrix.json', plan)
        freeze(self.root / 'confirmation' / (self.slot + '.json'), self.spec)
        write(self.study.attempt('prepare'), dict(status='complete'))
        write(self.study.gates / 'hardware.json', self.hardware)
        write(self.study.gates / 'data.json', dict(hash=self.manifest['hash']))
        for gate in ('A', 'B-Q', 'C-Q', 'selections'):
            write(self.study.gates / (gate + '.json'), {})

    def synthetic_run(self, *, interval=200):
        slot, spec, run = self.slot, self.spec, self.run
        spec['run']['evaluation_interval'] = interval
        report = evidence(spec, start=2*interval-200)
        cfg = report['config']
        cfg['data_hash'] = self.manifest['hash']
        report['binding'] = digest(dict(config=cfg, spec=spec))
        report['evaluations'] = [e for e in report['evaluations'] if e['step'] % interval == 0]
        events = event_directory(run, cfg, report['binding'], self.root / 'tensorboard' / slot, [])
        writer = TensorBoard(events, cfg, report['binding'], 0, limits=spec['run'])
        self.addCleanup(writer.close)
        for e in report['evaluations']:
            e.update(full_slice_losses=[e['loss']] * 4, subnetwork_slice_losses=[e['loss'] + .1] * 4)
            writer.evaluation(e)
        write(run / 'run.json', spec)
        (run / 'session-1.log').write_text('synthetic')
        with (run / 'rounds.jsonl').open('wb') as handle:
            for n in range(1, report['round']+1):
                step = n * cfg['H']
                summary = dict(lr=.0004*min(step, 1000)/1000, blocks={}, tokens=65536*cfg['H'],
                               clipped_fraction=0, mean_loss=2)
                handle.write(canonical(dict(step=step, round=n, summary=summary)) + b'\n')
                workers = {w: dict(losses=dict(mean=2, count=cfg['H']), norms={}, seconds=.99)
                           for w in cfg['workers']}
                writer.round(step, n, dict(workers=workers, synchronization_seconds=.01), 1.)
        writer.close()
        checkpoint = run / f"checkpoint-{report['steps']}"
        checkpoint.mkdir()
        files = {}
        for i in range(4):
            worker = checkpoint / f'worker-{i}.pt'
            worker.write_bytes(bytes([i]))
            files[worker.name] = dict(hash=file_hash(worker), bytes=1)
        write(checkpoint / 'complete.json', dict(format=4, files=files, config=cfg, step=report['steps'],
              round=report['round'], snapshot_count=len(report['evaluations']) if cfg['coverage'] < 1 else 0))
        report.update(data_verification_seconds=.1, checkpoint=checkpoint.name,
                      checkpoint_manifest_hash=file_hash(checkpoint / 'complete.json'))
        write(run / 'report.json', report)
        write(run / 'ledger.json', dict(format=4, binding=report['binding'], status='complete', spec=spec,
              sessions=[dict(status='complete', tensorboard_dir=str(events))], seconds=1,
              report_hash=file_hash(run / 'report.json')))
        write(self.study.attempt(slot), dict(status='complete', config=config_digest(spec),
              binding=report['binding'], elapsed=1.5, steps=report['steps'], reason='attained',
              hardware=self.hardware, report=file_hash(run / 'report.json'), rounds=file_hash(run / 'rounds.jsonl')))
        write(self.study.attempt(slot).with_suffix('.jsonl'), dict(gpus=self.ids))
        return report, events

    def test_training(self):
        report, events = self.synthetic_run()
        copy_slot(self.study, self.slot, self.spec, self.out)
        dest = self.out / 'runs' / self.slot
        self.assertEqual(read(dest / 'report.json'), report)
        self.assertEqual(len((dest / 'monitor.csv').read_text().splitlines()), 4)
        self.assertEqual(read(dest / 'telemetry.jsonl')['gpus'], [f'GPU-{i}' for i in range(4)])
        self.assertNotIn(self.ids[0], (dest / 'attempt.json').read_text())
        self.assertFalse(list(self.out.rglob('*.pt')))
        self.assertEqual(len(list(self.out.rglob('events.out.tfevents.*'))), 1)
        report['evaluations'][-1]['loss'] += .05
        with self.assertRaisesRegex(ValueError, 'TensorBoard mismatch'):
            verify_logging(self.slot, self.spec, report, self.run, events)
        (self.run / report['checkpoint'] / 'worker-2.pt').write_bytes(b'x')
        with self.assertRaisesRegex(ValueError, 'changed'):
            copy_slot(self.study, self.slot, self.spec, self.out)

    def test_alternate_grid(self):
        self.slot = 'D-B-202-B3'
        self.spec = self.jobs[self.slot]
        self.run = self.study.runs / self.slot
        report, events = self.synthetic_run(interval=400)
        copy_training_logs(self.slot, self.spec, report, self.run, events, self.out)
        lines = (self.out / 'runs' / self.slot / 'monitor.csv').read_text().splitlines()
        self.assertEqual([int(s.split(',')[0]) for s in lines[1:]], [0, 400, 800])

    def test_first_pair_is_binding(self):
        report, _ = self.synthetic_run()
        # Simulate an internally hashed run which continued one observation too far.
        report['evaluations'][0].update(loss=2., perplexity=math.exp(2))
        write(self.run / 'report.json', report)
        sha = file_hash(self.run / 'report.json')
        attempt = self.study.attempt(self.slot)
        ledger = self.run / 'ledger.json'
        write(attempt, dict(read(attempt), report=sha))
        write(ledger, dict(read(ledger), report_hash=sha))
        with self.assertRaisesRegex(ValueError, 'invalid stopping point'):
            copy_slot(self.study, self.slot, self.spec, self.out)
        self.assertFalse(self.out.exists())

    def test_holdout(self):
        report, _ = self.synthetic_run()
        cfg = report['config']
        slot = self.slot
        selection = final_evaluation.select(self.run, GPU / 'STRESS.md', P['holdout_seconds'], P['rss_bytes'])
        write(self.study.gates / 'holdouts.json', {slot: selection['hash']})
        write(self.study.attempt('select-' + slot), dict(status='complete', selection=selection['hash']))
        job = dict(selection_hash=selection['hash'], run=selection['run'])
        attempt = self.run / 'holdout/attempt'
        write(attempt / 'run.json', job)
        (attempt / 'session-1.log').write_text('synthetic')
        metrics = dict(split='holdout', target_unit='token', target_count=524288, loss=2., perplexity=math.exp(2),
                       step=report['steps'], estimated_evaluation_flops=evaluation_flops(cfg, 524288))
        payload = 4 * cfg['P']
        counters = dict(nccl_size_histogram={}, nccl_collective_calls=0, nccl_collective_operand_bytes=0,
                        nccl_training_operand_bytes=0, socket_application_bytes=payload+128,
                        by_category=dict(snapshot_evaluation=payload+128), payload_by_category=dict(snapshot_evaluation=payload))
        write(attempt / 'report.json', dict(selection=selection, state_unchanged=True, status='complete',
              communication_is_lower_bound=False, metrics=metrics, communication=counters))
        sha = file_hash(attempt / 'report.json')
        write(attempt / 'ledger.json', dict(format=4, spec=job, binding=selection['hash'], status='complete',
              seconds=1, sessions=[dict(status='complete')], report_hash=sha))
        key = self.study.attempt('holdout-' + slot)
        write(key, dict(status='complete', report=sha))
        write(key.with_suffix('.jsonl'), dict(gpus=self.ids))
        copy_holdout(self.study, slot, self.spec, self.out)
        exported = self.out / 'holdout' / slot
        self.assertEqual(file_hash(exported / 'attempt/report.json'), sha)
        self.assertEqual(read(exported / 'selection.json'), selection)
        self.assertNotIn(self.ids[0], (exported / 'attempt/telemetry.jsonl').read_text())
        self.assertFalse((self.out / 'runs').exists())
        write(key, dict(status='complete', report='wrong'))
        with self.assertRaisesRegex(ValueError, 'invalid holdout evidence'):
            copy_holdout(self.study, slot, self.spec, self.out)

    def test_prior_gate(self):
        with (patch.object(stage_d_arm, 'selected_jobs', return_value=(self.study, self.jobs)),
              patch.object(stage_d_arm, 'hardware', return_value=self.hardware) as hardware,
              patch.object(self.study, 'train') as train):
            with self.assertRaisesRegex(ValueError, 'has not run'):
                stage_d_arm.execute(self.root, list(self.jobs)[1], self.out)
            hardware.assert_not_called()
            train.assert_not_called()

    def test_one_slot_and_writer(self):
        original = stage_d_arm.study.launch
        with (patch.object(stage_d_arm, 'selected_jobs', return_value=(self.study, self.jobs)),
              patch.object(stage_d_arm, 'hardware', return_value=self.hardware),
              patch.object(stage_d_arm, 'launch') as launch,
              patch.object(stage_d_arm, 'copy_slot') as export,
              patch.object(self.study, 'report') as prior,
              patch.object(self.study, 'train', side_effect=lambda *args: stage_d_arm.study.launch()) as train):
            stage_d_arm.execute(self.root, self.slot, self.out)
            self.assertEqual(prior.call_count, list(self.jobs).index(self.slot))
            train.assert_called_once_with('d-150', self.slot, self.spec)
            launch.assert_called_once_with(tensorboard=True, tensorboard_dir=self.root / 'tensorboard' / self.slot)
            export.assert_called_once_with(self.study, self.slot, self.spec, self.out)
            self.assertIs(stage_d_arm.study.launch, original)


if __name__ == '__main__':
    unittest.main()

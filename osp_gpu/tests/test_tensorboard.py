"""Logging-only checks. No models, worker processes, GPU calls or corpus access."""
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from importlib.util import find_spec
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from osp_gpu.__main__ import main
from osp_gpu.config import configuration
from osp_gpu.data import data_identity
from osp_gpu.run import launch, new_run_directory, resolve, run_child
from osp_gpu.tensorboard_logging import TensorBoard, event_directory, method_name
from osp_gpu.tests.test_config import specification
from osp_gpu.utils import write


def round_result(cfg):
    workers = {}
    for index, name in enumerate(cfg['workers']):
        workers[name] = {'seconds': 1, 'losses': {'mean': index + 1.0, 'count': cfg['H']},
                         'norms': {'mean': 0.5} if cfg['local_updates'] else None}
    return {'workers': workers, 'synchronization_seconds': 0.2}


class Logging(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.base = Path(directory.name).resolve()
        self.output = self.base / 'osp-runs' / 'screening-60m-seed7' / 'c3'

    def test_cli_and_default_off(self):
        spec = self.base / 'spec.json'
        write(spec, specification())
        args = ['osp_gpu', 'run', '--config', str(spec), '--output', str(self.output)]
        with patch('osp_gpu.run.launch', return_value={'status': 'complete'}) as start, redirect_stdout(io.StringIO()):
            with patch('sys.argv', args):
                main()
            self.assertFalse(start.call_args.kwargs['tensorboard'])
            with patch('sys.argv', args + ['--tensorboard', '--tensorboard-dir', 'events']):
                main()
            self.assertEqual(start.call_args.kwargs, {'tensorboard': True, 'tensorboard_dir': Path('events'),
                                                      'experiment_dir': None})
        with patch('osp_gpu.tensorboard_logging.writer_type') as writer:
            TensorBoard(None, {}, 'id', 0).close()
            writer.assert_not_called()

    def test_timestamped_cli_runs_and_resume(self):
        def paused(command, log, *args):
            write(log.parent / 'report.json', {'status': 'paused'})
            return {'elapsed_seconds': 1, 'exit_code': 0, 'reason': None}

        spec = self.base / 'spec.json'
        write(spec, specification())
        args = ['osp_gpu', 'run', '--config', str(spec), '--experiment-dir', str(self.output.parent)]
        with patch('osp_gpu.run.datetime') as clock, patch('osp_gpu.run.writer_type'), \
                patch('osp_gpu.run.supervise', side_effect=paused) as supervisor, redirect_stderr(io.StringIO()):
            clock.now.return_value = datetime(2026, 12, 13, 5, 39, 14, tzinfo=timezone.utc)
            for flags, suffix in [([], ''), (['--tensorboard'], '-2')]:
                with patch('sys.argv', args + flags), redirect_stdout(io.StringIO()) as result:
                    main()
                root = Path(json.loads(result.getvalue())['output'])
                self.assertEqual(root, self.output.parent / ('DiLoCo-SDP-H3-20261213-053914Z' + suffix))
                self.assertEqual(supervisor.call_args.args[1].parent, root)
                first = json.loads((root / 'ledger.json').read_text())['sessions'][0]
                self.assertEqual('tensorboard_dir' in first, bool(flags))
                launch(specification(), root, resume=True, tensorboard=True)
                sessions = json.loads((root / 'ledger.json').read_text())['sessions']
                expected = self.base / 'osp-tensorboard' / root.parent.name / root.name
                self.assertEqual(Path(sessions[-1]['tensorboard_dir']), expected)
                if flags:
                    self.assertEqual(first['tensorboard_dir'], str(expected))
            clock.now.assert_called_with(timezone.utc)
            for invalid in [['--resume'], ['--output', str(self.output)]]:
                with patch('sys.argv', args + invalid), self.assertRaises(SystemExit):
                    main()
            self.assertEqual(supervisor.call_count, 4)

    def test_timestamped_runs_share_study_even_with_arm_suffix(self):
        study = self.output.parent
        configs = Path(__file__).resolve().parents[1] / 'configs' / 'screening_c4'
        for arm, method in [('r', 'DDP'), ('d50', 'DiLoCo-H50')]:
            _, cfg, _ = resolve(json.loads((configs / f'{arm}.json').read_text()))
            for base in (None, self.base / 'events'):
                with self.subTest(arm=arm, base=base):
                    root = new_run_directory(study / arm, cfg)
                    self.assertEqual(root.parent, study)
                    self.assertTrue(root.name.startswith(method + '-'))
                    self.assertFalse((study / arm).exists())
                    path = event_directory(root, cfg, 'abc', base, [], name=root.name)
                    self.assertEqual(path, (base or self.base / 'osp-tensorboard') / study.name / root.name)
        custom = self.base / 'custom' / 'd50'
        self.assertEqual(new_run_directory(custom, cfg).parent, custom)

    def test_missing_dependency_does_not_reserve(self):
        with patch.dict('sys.modules', {'torch.utils.tensorboard': None}):
            with self.assertRaisesRegex(RuntimeError, 'pip install tensorboard'):
                launch(specification(), self.output, tensorboard=True)
        self.assertFalse(self.output.exists())

    def test_tags_across_methods_and_worker_counts(self):
        for arm, label, count in [('R', 'DDP', 2), ('R', 'R-manual', 1), ('D50', 'DiLoCo-H50', 8),
                                  ('C32', 'DiLoCo-SDP-H32', 4), ('O', 'SDP', 3), ('A2', 'Average-SDP-H2', 2)]:
            with self.subTest(arm=arm, count=count):
                options = {}
                if label == 'DDP':
                    options = dict(gradient_backend='ddp', devices=['cuda:0', 'cuda:1'], transport='nccl')
                cfg = configuration('lm', arm, workers=count, **options)
                cfg['data_hash'] = 'fixture'
                self.assertEqual(method_name(cfg), label)
                with patch('osp_gpu.tensorboard_logging.writer_type') as factory:
                    logger = TensorBoard(self.base, cfg, 'id', 0)
                    logger.round(cfg['H'], 1, round_result(cfg), 2)
                    logger.close()
                writer = factory.return_value.return_value
                writer.close.assert_called_once()
                writer.add_text.assert_called_once()
                tags = {c.args[0]: c.args[1] for c in writer.add_scalar.call_args_list}
                self.assertEqual(tags['Loss/train'], (count + 1) / 2)
                self.assertEqual(tags[f'Loss/train_mean/worker-{count-1}'], count)
                self.assertEqual('Optimizer/gradient_norm_mean/worker-0' in tags, cfg['local_updates'])
                self.assertEqual(tags['Performance/targets_per_second'],
                                 count * cfg['H'] * cfg['batch_size'] * cfg['model']['block_size'] / 2)

    def test_parallel_sweeps_and_resume_identity(self):
        cfg = configuration(arm='C3')
        first = event_directory(self.output, cfg, 'abc', None, [])
        self.assertEqual(first, self.base / 'osp-tensorboard' / self.output.parent.name / 'DiLoCo-SDP-H3')
        sessions = [{'tensorboard_dir': str(first)}, {}]
        second = event_directory(self.output.with_name('other'), cfg, 'abc', None, [])
        self.assertNotEqual(first, second)
        self.assertEqual(event_directory(self.output, cfg, 'abc', None, sessions), first)
        with self.assertRaises(ValueError):
            event_directory(self.output, cfg, 'def', None, sessions)
        with self.assertRaises(ValueError):
            event_directory(self.output, cfg, 'abc', self.base / 'different', sessions)

    def test_resume_uses_custom_directory_and_checks_before_reservation(self):
        def paused(*args):
            write(self.output / 'report.json', {'status': 'paused'})
            return {'elapsed_seconds': 1, 'exit_code': 0, 'reason': None}

        with patch('osp_gpu.run.supervise', side_effect=paused) as supervisor, \
                patch('osp_gpu.run.writer_type'), redirect_stderr(io.StringIO()):
            launch(specification(), self.output, tensorboard=True, tensorboard_dir=self.base / 'custom')
            with self.assertRaisesRegex(ValueError, 'original TensorBoard root'):
                launch(specification(), self.output, resume=True, tensorboard=True, tensorboard_dir=self.base / 'other')
            launch(specification(), self.output, resume=True, tensorboard=True)
        self.assertEqual(supervisor.call_count, 2)
        sessions = json.loads((self.output / 'ledger.json').read_text())['sessions']
        self.assertEqual(sessions[0]['tensorboard_dir'], sessions[1]['tensorboard_dir'])

    def test_coordinator_mirrors_existing_records_once(self):
        def fake_supervisor(*args):
            with patch('osp_gpu.run.ProcessTraining') as runtime, patch('osp_gpu.run.os.getppid', return_value=os.getpid()):
                train = runtime.return_value
                train.cfg = ledger_cfg
                train.step = train.round = 0
                def advance():
                    train.round += 1
                    train.step += ledger_cfg['H']
                    return round_result(ledger_cfg)
                def save(path, extra):
                    write(path / 'complete.json', {'step': train.step})
                    return {'files': {}}
                train.advance.side_effect = advance
                train.save.side_effect = save
                train.evaluate.side_effect = lambda split: dict(split=split, step=train.step, loss=2., target_count=4)
                profile = dict(rss_peak_bytes=123, cuda_peak_allocated=45, cuda_peak_reserved=67)
                stats = dict(by_category={'training_control': 7}, payload_by_category={})
                train.endpoint.stats.return_value = stats
                train.inspect.return_value = {
                    name: dict(clipped=1, inventory={}, profile=profile.copy(), stats=stats)
                    for name in [*ledger_cfg['workers'], 'evaluator']}
                run_child(self.output)
            return {'elapsed_seconds': 1, 'exit_code': 0, 'reason': None}

        spec = specification()
        ledger_cfg = resolve(spec)[1]
        ledger_cfg['data_hash'] = data_identity('residual', None, model=ledger_cfg['model'], dataset=ledger_cfg['dataset'])
        with patch('osp_gpu.run.supervise', side_effect=fake_supervisor), patch('osp_gpu.run.writer_type'), \
                patch('osp_gpu.tensorboard_logging.writer_type') as factory, redirect_stderr(io.StringIO()):
            result = launch(spec, self.output, tensorboard=True, tensorboard_dir=self.base / 'events')
        self.assertEqual(result['status'], 'complete')
        ledger = json.loads((self.output / 'ledger.json').read_text())
        self.assertEqual(ledger['sessions'][0]['tensorboard_dir'], factory.return_value.call_args.kwargs['log_dir'])
        writer = factory.return_value.return_value
        writer.close.assert_called_once()
        calls = [c.args for c in writer.add_scalar.call_args_list]
        for tag, steps in [('Loss/train', [3, 6]), ('Loss/validation', [0, 3, 6]),
                           ('Communication/nccl_collective_operand_bytes', [0, 3, 6])]:
            self.assertEqual([step for name, _, step in calls if name == tag], steps)
        self.assertNotIn('Communication/physical_link_bytes', [name for name, _, _ in calls])
        self.assertIn(('Memory/cuda_peak_allocated/worker-3', 45, 6), calls)
        self.assertIn(('Memory/rss_peak_bytes/evaluator', 123, 3), calls)
        self.assertEqual(len((self.output / 'rounds.jsonl').read_text().splitlines()), 2)
        self.assertEqual(len(json.loads((self.output / 'report.json').read_text())['evaluations']), 3)

    def test_io_error_disables_writer(self):
        cfg = configuration()
        cfg['data_hash'] = 'fixture'
        writer = Mock()
        writer.add_scalar.side_effect = OSError('disk full')
        with patch('osp_gpu.tensorboard_logging.writer_type', return_value=Mock(return_value=writer)), \
                redirect_stderr(io.StringIO()) as errors:
            logger = TensorBoard(self.base, cfg, 'id', 0)
            logger.round(1, 1, round_result(cfg), 1)
            logger.close()
        self.assertIn('disk full', errors.getvalue())
        writer.close.assert_called_once()

    @unittest.skipUnless(find_spec('tensorboard'), 'optional tensorboard package unavailable')
    def test_event_file_round_trip(self):
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        cfg = configuration(arm='D50', workers=2)
        cfg['data_hash'] = 'fixture'
        for start in (0, 50):
            logger = TensorBoard(self.base, cfg, 'id', start)
            logger.round(start + 50, 1 + start // 50, round_result(cfg), 2)
            logger.close()
        events = EventAccumulator(str(self.base)).Reload()
        self.assertEqual([(v.step, v.value) for v in events.Scalars('Loss/train')], [(50, 1.5), (100, 1.5)])

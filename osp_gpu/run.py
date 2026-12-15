"""Resolve a study specification, supervise one bounded run, and record results."""
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import signal
import sys
import time

from .config import configuration
from .data import data_identity, validate_capacity
from .data_verification import verify_data
from .guard import locked, reserve, finish, supervise
from .metrics import communication, add_communication, training_flops, training_transfer_bytes, evaluation_flops
from .runtime import ProcessTraining
from .tensorboard_logging import TensorBoard, event_directory, method_name, writer_type
from .utils import canonical, file_hash, write


def resolve(spec):
    """Validate configuration without constructing any models or CUDA contexts."""
    spec = json.loads(canonical(spec))
    allowed = {'model', 'experiment', 'training', 'execution', 'run', 'data_root', 'dataset'}
    if set(spec) - allowed:
        raise ValueError('unknown configuration sections')
    for section in allowed - {'data_root', 'dataset'}:
        if not isinstance(spec.get(section), dict):
            raise ValueError('missing dictionary section: ' + section)
    permitted = {
        'experiment': {'arm', 'coverage', 'workers', 'assignment'},
        'training': {'seed', 'lr', 'compute_schedule', 'batch_size', 'shuffle_block_segments',
                     'optimizer', 'lr_schedule', 'outer_optimizer', 'grad_clip_norm', 'microbatch_size'},
        'execution': {'devices', 'transport', 'evaluation_device', 'evaluation_segments', 'evaluation_batch_size',
                      'concurrent', 'timeout', 'precision', 'attention_backend', 'gradient_backend',
                      'compile_ddp', 'fused_ce', 'ddp_monitor', 'compile_local', 'parallel_monitor', 'research_metrics', 'checkpoint_layout'},
        'run': {'steps', 'evaluation_interval', 'checkpoint_interval', 'seconds', 'rss_bytes', 'max_sessions', 'quality_target', 'allow_data_reuse'},
    }
    for section, keys in permitted.items():
        if set(spec[section]) - keys:
            raise ValueError('unknown keys in ' + section)
    if 'arm' not in spec['experiment'] or not {'devices', 'transport'} <= spec['execution'].keys():
        raise ValueError('arm, devices, and transport must be explicit')
    execution = spec['execution']
    execution.setdefault('concurrent', True)
    execution.setdefault('timeout', 120)
    if type(execution['concurrent']) is not bool or type(execution['timeout']) not in (int, float) or not math.isfinite(execution['timeout']) or execution['timeout'] <= 0:
        raise ValueError('invalid concurrency or timeout')
    arguments = {**spec['experiment'], **spec['training'],
                 **{k: v for k, v in execution.items() if k not in ('concurrent', 'timeout')},
                 'kind': spec['model'].get('kind', 'lm'), 'model': spec['model'], 'dataset': spec.get('dataset')}
    cfg = configuration(**arguments)
    if cfg['gradient_backend'] == 'ddp' and not execution['concurrent']:
        raise ValueError('DDP backward requires concurrent workers')
    if cfg.get('parallel_monitor') and not execution['concurrent']:
        raise ValueError('parallel_monitor requires concurrent workers')
    spec['dataset'] = cfg['dataset']
    arguments['dataset'] = cfg['dataset']
    # Freeze the effective architecture choices in generated plans and run.json.
    if cfg['kind'] == 'lm':
        for key in ('position_encoding', 'rope_theta', 'norm', 'activation', 'linear_bias', 'residual_init'):
            spec['model'][key] = cfg['model'][key]
    # Store the effective optimizer/schedule values even when the input omitted defaults.
    for key in ('lr', 'optimizer', 'lr_schedule', 'outer_optimizer', 'grad_clip_norm'):
        spec['training'][key] = cfg[key]
        arguments[key] = cfg[key]
    limits = spec['run']
    limits.setdefault('evaluation_interval', cfg['H'])
    limits.setdefault('checkpoint_interval', limits['evaluation_interval'])
    limits.setdefault('max_sessions', 2)
    limits.setdefault('quality_target', None)
    limits.setdefault('allow_data_reuse', True)
    if cfg.get('checkpoint_layout') == 'weights' and limits['max_sessions'] != 1:
        raise ValueError('weights-only endpoints cannot resume')
    if type(limits['allow_data_reuse']) is not bool:
        raise ValueError('allow_data_reuse must be boolean')
    for key in ('steps', 'evaluation_interval', 'checkpoint_interval', 'rss_bytes', 'max_sessions'):
        if type(limits.get(key)) is not int or limits[key] <= 0:
            raise ValueError(key + ' must be a positive integer')
    for key in ('steps', 'evaluation_interval', 'checkpoint_interval'):
        if limits[key] % cfg['H']:
            raise ValueError(key + ' must end on synchronization boundaries')
    if type(limits.get('seconds')) not in (int, float) or not math.isfinite(limits['seconds']) or limits['seconds'] <= 0:
        raise ValueError('positive finite seconds budget required')
    target = limits['quality_target']
    if target is not None and (type(target) not in (int, float) or not math.isfinite(target) or target < 0):
        raise ValueError('quality_target must be nonnegative and finite or null')
    if cfg['kind'] == 'lm':
        if not spec.get('data_root'):
            raise ValueError('LM runs require a prepared data_root')
        spec['data_root'] = str(Path(spec['data_root']).expanduser().resolve())
    else:
        spec['data_root'] = None
    return spec, cfg, arguments


def new_run_directory(parent, cfg):
    """Use an exclusive mkdir so simultaneous launches never share a ledger."""
    parent = Path(parent).expanduser().resolve()
    # Accept the old osp-runs/<study>/<arm> layout as a study path. The
    # timestamped run name already identifies the arm in both trees.
    if parent.parent.parent.name == 'osp-runs' and parent.name.lower() == cfg['arm'].lower():
        parent = parent.parent
    parent.mkdir(parents=True, exist_ok=True)
    name = f"{method_name(cfg)}-{datetime.now(timezone.utc):%Y%m%d-%H%M%SZ}"
    path = parent / name
    index = 1
    while True:
        try:
            path.mkdir()
            return path
        except FileExistsError:
            index += 1
            path = parent / f'{name}-{index}'


def launch(spec, output=None, resume=False, *, tensorboard=False, tensorboard_dir=None, experiment_dir=None):
    if (output is None) == (experiment_dir is None):
        raise ValueError('choose exactly one of output or experiment_dir')
    if resume and experiment_dir is not None:
        raise ValueError('resume requires the exact output directory')
    spec, cfg, _ = resolve(spec)
    if tensorboard_dir is not None and not tensorboard:
        raise ValueError('tensorboard_dir requires tensorboard=True')
    if tensorboard:
        writer_type()  # Fail before data verification or a ledger reservation.
    started = time.monotonic()
    verified = verify_data(spec['data_root'], cfg['dataset']) if cfg['kind'] == 'lm' else None
    cfg['data_hash'] = data_identity(cfg['kind'], spec['data_root'], model=cfg['model'], dataset=cfg['dataset'], verified=verified)
    validate_capacity(cfg, spec['data_root'], verified=verified,
                      required_steps=None if spec['run']['allow_data_reuse'] else spec['run']['steps'])
    verification_seconds = time.monotonic() - started
    binding = sha256(canonical({'spec': spec, 'config': cfg})).hexdigest()
    if experiment_dir is not None:
        root = new_run_directory(experiment_dir, cfg)
        print(f'Run directory: {root}', file=sys.stderr, flush=True)
    else:
        root = Path(output).resolve()

    def prepare_logging(sessions):
        metadata = {}
        if experiment_dir is not None or (sessions and sessions[0].get('timestamped')):
            metadata['timestamped'] = True
        if tensorboard:
            path = event_directory(root, cfg, binding, tensorboard_dir, sessions,
                                   name=root.name if metadata.get('timestamped') else None)
            print(f'TensorBoard event directory: {path}', file=sys.stderr, flush=True)
            metadata['tensorboard_dir'] = str(path)
        return metadata

    with locked(root):
        remaining, session = reserve(root, spec, binding, resume, prepare_session=prepare_logging)
        command = [sys.executable, '-m', 'osp_gpu', '_child', '--output', str(root)]
        if resume:
            command.append('--resume')
        try:
            write(root / 'data-verification.json', {'receipt': verified, 'seconds': verification_seconds})
            result = supervise(command, root / f'session-{session}.log', remaining, spec['run']['rss_bytes'])
        except BaseException:
            finish(root, {'elapsed_seconds': remaining, 'reason': 'supervisor_exception'}, 'failed')
            raise
        report_path = root / 'report.json'
        report = json.loads(report_path.read_text()) if report_path.exists() else {}
        status = report.get('status')
        if result['exit_code'] != 0 or result['reason'] is not None or status not in ('complete', 'paused'):
            status = 'failed'
            report.update(status='failed', communication_is_lower_bound=True, supervisor=result)
            write(report_path, report)
        finish(root, result, status)
        return {'status': status, 'output': str(root), **result}


def run_child(root, resume=False):
    """Only the supervisor's reserved child may execute training."""
    root = Path(root).resolve()
    spec, cfg, arguments = resolve(json.loads((root / 'run.json').read_text()))
    verification = json.loads((root / 'data-verification.json').read_text())
    verified = verification['receipt']
    if cfg['kind'] == 'lm' and verified is None:
        raise ValueError('LM child requires launch-time corpus verification')
    cfg['data_hash'] = data_identity(cfg['kind'], spec['data_root'], model=cfg['model'], dataset=cfg['dataset'], verified=verified)
    validate_capacity(cfg, spec['data_root'], verified=verified,
                      required_steps=None if spec['run']['allow_data_reuse'] else spec['run']['steps'])
    ledger = json.loads((root / 'ledger.json').read_text())
    binding = sha256(canonical({'spec': spec, 'config': cfg})).hexdigest()
    if (ledger.get('format') != 4 or ledger['status'] != 'running' or ledger['binding'] != binding
            or ledger['sessions'][-1]['supervisor_pid'] != os.getppid()):
        raise ValueError('child requires an active reservation owned by its parent')
    report_path = root / 'report.json'
    previous = json.loads(report_path.read_text()) if resume else {}
    if resume and (previous.get('status') != 'paused' or previous.get('binding') != binding):
        raise ValueError('only the bound clean pause may resume')
    checkpoint = previous.get('checkpoint')
    if checkpoint:
        path = root / checkpoint
        if path.parent != root or file_hash(path / 'complete.json') != previous['checkpoint_manifest_hash']:
            raise ValueError('checkpoint selection changed')
        saved_record = json.loads((path / 'complete.json').read_text())
        if saved_record['step'] != previous['steps']:
            raise ValueError('checkpoint/report skew')
        checkpoint = path
    if resume and checkpoint is None:
        raise ValueError('clean pause has no checkpoint')
    carry = previous.get('communication', {})
    evaluations = previous.get('evaluations', [])
    limits = spec['run']
    report = {**previous, 'status': 'running', 'binding': binding, 'config': cfg,
              'evaluations': evaluations, 'communication_is_lower_bound': False,
              'data_verification_seconds': previous.get('data_verification_seconds', 0) + verification['seconds'],
              'accounting_scope': 'Budget includes training targets, training FLOPs and training tensor transfer only. '
                                  'Raw counters include monitoring through inspection and exclude process bootstrap '
                                  'and shutdown. Physical traffic is unknown.'}
    stop = False
    def request_stop(signum, frame):
        nonlocal stop
        stop = True
    old_signals = {s: signal.signal(s, request_stop) for s in (signal.SIGTERM, signal.SIGINT)}
    started = time.monotonic()
    train = None
    events = TensorBoard(ledger['sessions'][-1].get('tensorboard_dir'), cfg, binding,
                         previous.get('steps', 0), limits=limits)

    def observe():
        inspected = train.inspect()
        resources = {name: value['profile'] for name, value in inspected.items()}
        for name, profile in resources.items():
            for key in ('rss_peak_bytes', 'cuda_peak_allocated', 'cuda_peak_reserved'):
                profile[key] = max(profile[key], previous.get('resources', {}).get(name, {}).get(key, 0))
        report.update(steps=train.step, round=train.round,
                      communication=add_communication(carry, communication(train, inspected)),
                      resources=resources,
                      clipped_updates={name: value['clipped'] for name, value in inspected.items() if name.startswith('worker-')},
                      state_inventory={name: value['inventory'] for name, value in inspected.items()},
                      estimated_training_flops=training_flops(cfg, train.step),
                      modeled_training_transfer_bytes=training_transfer_bytes(cfg, train.step),
                      training_targets=train.step * cfg['num_workers'] * cfg['batch_size'] *
                          (cfg['model']['block_size'] if cfg['kind'] == 'lm' else 1),
                      elapsed_child_seconds=previous.get('elapsed_child_seconds', 0) + time.monotonic() - started)
        write(report_path, report)

    def evaluate():
        value = train.evaluate('monitor' if cfg['kind'] == 'lm' else 'validation')
        value['estimated_evaluation_flops'] = evaluation_flops(cfg, value['target_count'])
        evaluations.append(value)
        observe()
        if cfg.get('research_metrics'):
            value['resources'] = report['resources']
            value['elapsed_run_seconds'] = verification['seconds'] + time.time() - ledger['sessions'][-1]['started_unix']
        value['communication'] = report['communication']
        value['elapsed_child_seconds'] = report['elapsed_child_seconds']
        value['estimated_training_flops'] = report['estimated_training_flops']
        value['modeled_training_transfer_bytes'] = report['modeled_training_transfer_bytes']
        value['training_targets'] = report['training_targets']
        write(report_path, report)
        events.evaluation(value)

    def save():
        name = f'checkpoint-{train.step}'
        path = root / name
        if report.get('checkpoint') != name:
            start_save = time.monotonic()
            record = train.save(path, {})
            if cfg.get('research_metrics'):
                report.setdefault('checkpoints', []).append(dict(
                    step=train.step, seconds=time.monotonic()-start_save,
                    bytes=sum(v['bytes'] for v in record['files'].values())))
            report.update(checkpoint=name, checkpoint_manifest_hash=file_hash(path / 'complete.json'))
            report['checkpoint_bytes_written'] = report.get('checkpoint_bytes_written', 0) + sum(
                value['bytes'] for value in record['files'].values()) + (path / 'complete.json').stat().st_size
        observe()

    try:
        train = ProcessTraining(**arguments, run_id=binding, data_root=spec['data_root'],
                                concurrent=spec['execution']['concurrent'], timeout=spec['execution']['timeout'],
                                checkpoint=checkpoint, verified_data=verified)
        if train.cfg != cfg:
            raise ValueError('runtime plan changed')
        if cfg.get('research_metrics'):
            report['initialization_seconds'] = time.monotonic() - started
        if not evaluations:
            evaluate()
            events.observation(report)
        attained = False
        while train.step < limits['steps'] and not stop:
            round_start = time.monotonic()
            result = train.advance()
            report['last_round'] = result
            round_seconds = time.monotonic() - round_start
            if cfg.get('research_metrics'):
                from .optim import schedule
                from .diagnostics import summarize
                result['summary'] = summarize(
                    result['workers'], cfg['H'], round_seconds, result['synchronization_seconds'],
                    cfg['H'] * cfg['num_workers'] * cfg['batch_size'] * cfg['model']['block_size'],
                    schedule(cfg['lr'], train.step - 1, cfg['compute_schedule'], cfg['lr_schedule']))
            report['training_round_wall_seconds'] = report.get('training_round_wall_seconds', 0) + round_seconds
            if cfg.get('research_metrics'):
                cold = report.setdefault('first_round_seconds', round_seconds)
                if train.round > 1:
                    report['warm_targets_per_second'] = ((train.round - 1) * result['summary']['tokens']
                                                         / (report['training_round_wall_seconds'] - cold))
            report['local_compute_seconds_sum'] = report.get('local_compute_seconds_sum', 0) + sum(
                value['seconds'] for value in result['workers'].values())
            report['synchronization_seconds'] = report.get('synchronization_seconds', 0) + result['synchronization_seconds']
            with (root / 'rounds.jsonl').open('ab') as log:
                log.write(canonical({'step': train.step, 'round': train.round,
                                     'round_wall_seconds': round_seconds, **result}) + b'\n')
                log.flush()
            events.round(train.step, train.round, result, round_seconds)
            if train.step % limits['evaluation_interval'] == 0 or train.step == limits['steps']:
                evaluate()
                q = limits['quality_target']
                attained = q is not None and len(evaluations) >= 2 and all(e['loss'] <= q for e in evaluations[-2:])
            if train.step % limits['checkpoint_interval'] == 0 or attained:
                save()
            if attained:
                break
            # A checkpoint may inspect again at the same step. Emit the latest counters once.
            if report['steps'] == train.step and train.step < limits['steps'] and not stop:
                events.observation(report)
        save()
        events.observation(report)
        report.update(status='paused' if stop and train.step < limits['steps'] and not attained else 'complete',
                      quality_target_attained=attained)
        write(report_path, report)
        train.close()
        train = None
    except BaseException as exc:
        report.update(status='failed', reason=str(exc), communication_is_lower_bound=True)
        write(report_path, report)
        raise
    finally:
        events.close()
        if train:
            train.close(abort=True)
        for signum, handler in old_signals.items():
            signal.signal(signum, handler)

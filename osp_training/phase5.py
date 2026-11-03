"""One capped Phase 5 attempt, using the same actual IPC path for every arm."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import shutil
import subprocess
import time
import traceback
import torch
from .budget import ROOT, finish, ledger, resume_attempt
from .engine import canonical, provenance
from .processes import ProcessTraining, WORKERS
from .resources import Monitor
from .run import validate_resume_report, rewind_report
from .study import DIRECTORY, reserve


def flops(cfg):
    total = 0
    for i in range(4):
        blocks = len({n.split('.')[1] for n, hs in cfg['holders'].items() if n.startswith('blocks.') and i in hs})
        b, t, d, ff = 2, 128, 128, 512
        forward = blocks*(8*b*t*d*d + 4*b*t*d*ff + 4*b*t*t*d) + 2*b*t*d*256
        total += 3*forward + 16*cfg['P_i'][i]
    total += sum(math.prod(cfg['shapes'][n]) * ((8*len(hs)+1)/cfg['H'] if cfg['local_updates'] else len(hs)+3)
                 for n, hs in cfg['holders'].items())
    return total


def communication(train, inspection=None, previous=None):
    inspection = train.inspect() if inspection is None else inspection
    endpoints = {p: info['stats'] for p, info in inspection.items()}
    endpoints['coordinator'] = train.endpoint.stats()
    totals, payloads, messages = Counter(), Counter(), Counter()
    for stats in endpoints.values():
        totals.update(stats['by_category']); payloads.update(stats['payload_by_category']); messages.update(stats['messages_by_category'])
    if previous:
        totals.update(previous['by_category']); payloads.update(previous['payload_by_category']); messages.update(previous['messages_by_category'])
    return {'application_bytes': sum(totals.values()), 'by_category': dict(totals),
            'payload_by_category': dict(payloads), 'messages_by_category': dict(messages),
            'endpoints_current_process': endpoints,
            'max_worker_bytes_current_process': max(endpoints[p]['application_bytes'] for p in WORKERS),
            'wire_bytes': None, 'transport': 'direct AF_UNIX stream sockets; exact sender application writes, no physical IP/WAN wire measurement',
            'favorable_full_baseline_bytes': sum(totals.values())-totals['snapshot_evaluation']}


def write(path, obj):
    temp = path.with_suffix('.tmp'); temp.write_text(json.dumps(obj, indent=2, sort_keys=True)+'\n'); temp.replace(path)


def run(args, *, flop_matched=False, target_quality=False):
    if flop_matched and target_quality: raise ValueError('select one study')
    torch.set_num_threads(2); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    directory, reserve_run, compute_schedule, evaluation_steps = DIRECTORY, reserve, None, None
    finish_run, study_check = finish, None
    if flop_matched:
        from . import flopmatch
        if args.resume_id: raise ValueError('addendum has no retry/resume allocation')
        directory, reserve_run = flopmatch.DIRECTORY, flopmatch.reserve
        plan = flopmatch.allocation(args.arm)
        compute_schedule, evaluation_steps = plan['compute_schedule'], plan['evaluation_steps']
    if target_quality:
        from . import targetstudy, targetbudget
        if args.resume_id: raise ValueError('target study has no retry/resume allocation')
        directory, reserve_run, finish_run = targetstudy.DIRECTORY, targetstudy.reserve, targetbudget.finish
        study_check = targetbudget.check_time
        plan = targetstudy.allocation(args.arm)
        compute_schedule, evaluation_steps = plan['compute_schedule'], plan['evaluation_steps']
    config = {key: getattr(args, key) for key in ('arm', 'stage', 'steps', 'seed', 'lr', 'coverage', 'concurrent')}
    config.update(kind='lm', fixed=False)
    prior = resume_attempt(args.resume_id) if args.resume_id else None
    if prior:
        config = {key: prior[key] for key in config}
    attempt_id = args.resume_id or reserve_run(config)
    offset = prior['previous_elapsed_seconds'] if prior else 0
    start = time.monotonic()-offset
    local_directory = '.phase5_target/runs' if target_quality else ('.phase5_flops/runs' if flop_matched else '.phase5/runs')
    out = ROOT / local_directory / attempt_id; out.mkdir(parents=True, exist_ok=True)
    report_dir = directory / 'results'; report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f'{attempt_id}.json'
    report = {'id': attempt_id, 'config': config, 'status': 'running', 'reason': '', 'steps_completed': 0,
              'consumed_steps': 0, 'elapsed_seconds': offset, 'runtime_source': provenance(),
              'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
              'evaluations': [], 'compute_seconds': 0., 'synchronization_seconds': 0., 'evaluation_seconds': 0.,
              'checkpoint_seconds': 0., 'checkpoint_bytes_written': 0}
    if flop_matched or target_quality:
        report.update(addendum='target_quality' if target_quality else 'flop_matched', planned_allocation=plan,
                      freeze_sha256=sha256((directory/'freeze.json').read_bytes()).hexdigest())
    if target_quality: report['target_status'] = 'incomplete'
    if target_quality: write(report_path, report)
    old_communication = None
    prior_accounting_complete = True
    if prior:
        report = json.loads(report_path.read_text())
        report.update(status='running', reason='', consumed_steps=prior['consumed_steps'])
        report['previous_resources'] = report.get('resources', [])
        old_communication = report['communication']
        prior_accounting_complete = report.get('accounting_complete', False)
    source = out / 'source'
    if not source.exists():
        for relative in provenance()['sources']:
            destination = source / relative; destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / relative, destination)
    train = monitor = None
    try:
        monitor = Monitor(start, study_check=study_check)
        if monitor.guard.samples[-1]['rss_bytes'] + 2*1024**3 >= 10*1024**3: raise MemoryError('two GiB preallocation forecast exceeds project ceiling')
        checkpoint = None
        if prior:
            checkpoint = out / f"checkpoint-{report['last_checkpoint']['step']}"
            record = json.loads((checkpoint / 'complete.json').read_bytes())
            validate_resume_report(report, record)
        train = ProcessTraining('lm', config['arm'], config['seed'], config['lr'], config['coverage'], run_id=attempt_id,
                                data_root=ROOT / '.phase4/data', concurrent=config['concurrent'], timeout=120,
                                checkpoint=checkpoint, on_spawn=monitor.add,
                                profile_dir=out / 'profiles' if config['stage'] == 'probe' else None,
                                compute_schedule=compute_schedule)
        monitor.check()
        report['manifest'] = train.cfg
        report['bootstrap_metadata'] = {'canonical_manifest_bytes': len(canonical(train.cfg)), 'recipients': 5,
            'measured_bootstrap_bytes': None, 'scope': 'stdlib multiprocessing bootstrap/config/descriptor IPC is unmeasured setup traffic; protocol frame totals exclude it. Startup time/RSS included.'}
        report['data_manifest'] = json.loads((ROOT / '.phase4/data/manifest.json').read_bytes())
        if train.cfg['data_hash'] != report['data_manifest']['hash']: raise ValueError('data identity mismatch')
        report['estimated_flops_per_training_step'] = flops(train.cfg)
        report['flop_limitations'] = 'Structural matrix counts; backward2x forward, Adam16ops/parameter, aggregation estimated. Norm/GELU/softmax/index/clipping/hash/serialization omitted. Native CPU times are separate.'
        split = 'tune' if config['stage'] == 'tuning' else 'monitor'
        if prior: rewind_report(report, train.step)

        def evaluation():
            result = train.evaluate(split)
            inspection = train.inspect()
            report['inspection'] = inspection
            result.update(elapsed_seconds=time.monotonic()-start,
                          communication=communication(train, inspection, old_communication),
                          training_target_exposures=report['consumed_steps']*1024,
                          estimated_training_flops=report['consumed_steps']*flops(train.cfg),
                          estimated_forward_flops=131072*(6*(8*128**2+4*128*512+4*128*128)+2*128*256),
                          state_hash=train.state_hash(inspection))
            result['estimated_total_flops'] = result['estimated_training_flops'] + result['estimated_forward_flops'] + sum(e['estimated_forward_flops'] for e in report['evaluations']+report.get('discarded_evaluations', []))
            if evaluation_steps is not None:
                result.update(desired_training_compute_fraction=evaluation_steps.index(train.step)/16,
                              realized_training_compute_fraction=result['estimated_training_flops']/compute_schedule['budget'])
            report['evaluations'].append(result); report['evaluation_seconds'] += result['evaluation_seconds']
            report['communication'] = result['communication']; report['snapshot_count'] = train.snapshot_count

        if not prior: evaluation()
        print(json.dumps({'id': attempt_id, 'step': train.step, 'initial_loss': report['evaluations'][-1]['loss']}), flush=True)
        with (out / 'rounds.jsonl').open('a' if prior else 'w') as log:
            while train.step < config['steps']:
                monitor.check()
                if report['consumed_steps'] + train.cfg['H'] > config['steps']: raise TimeoutError('consumed step allowance exhausted')
                # Charge the complete requested round before dispatch; a failed partial
                # round cannot silently recover its consumed allowance on restart.
                report['consumed_steps'] += train.cfg['H']
                result = train.advance()
                report['steps_completed'] = train.step
                report['compute_seconds'] += sum(worker['seconds'] for worker in result['workers'].values())
                report['synchronization_seconds'] += result['synchronization_seconds']
                log.write(json.dumps(dict(result, step=train.step, round=train.round, elapsed_seconds=time.monotonic()-start))+'\n'); log.flush()
                if (train.step in evaluation_steps if evaluation_steps is not None else train.step % 128 == 0 or train.step == config['steps']):
                    monitor.check()
                    if config['stage'] != 'resource': evaluation()
                    tick = time.monotonic(); path = out / f'checkpoint-{train.step}'
                    record = train.save(path, {'attempt_id': attempt_id, 'data_hash': train.cfg['data_hash'], 'consumed_steps': report['consumed_steps'], 'elapsed_before_write': time.monotonic()-start})
                    byte_count = sum(p.stat().st_size for p in path.iterdir())
                    report['checkpoint_seconds'] += time.monotonic()-tick; report['checkpoint_bytes_written'] += byte_count
                    report['last_checkpoint'] = {'path': str(path.relative_to(ROOT)), 'step': train.step, 'state_hash': record['state_hash'], 'bytes': byte_count, 'files': record['files']}
                    for old in out.glob('checkpoint-*'):
                        if old != path: shutil.rmtree(old)
                    report['inspection'] = train.inspect()
                    report['communication'] = communication(train, report['inspection'], old_communication)
                    expected_payload = train.round*train.cfg['training_payload_bytes_per_round']
                    measured_payload = report['communication']['payload_by_category'].get('training_tensor', 0)
                    if (not prior and measured_payload != expected_payload) or measured_payload < expected_payload: raise ValueError('training payload accounting discrepancy')
                    report.update(elapsed_seconds=time.monotonic()-start, resources=monitor.samples, snapshot_count=train.snapshot_count)
                    write(report_path, report)
                    print(json.dumps({'id': attempt_id, 'step': train.step, 'elapsed_seconds': report['elapsed_seconds'], 'loss': report['evaluations'][-1]['loss'], 'application_bytes': report['communication']['application_bytes']}), flush=True)
                    if target_quality and targetstudy.first_crossing(report['evaluations'], config['arm']) is not None:
                        report['target_status'] = 'attained'
                        break
        if flop_matched and ([e['step'] for e in report['evaluations']] != evaluation_steps
                             or report['consumed_steps']*flops(train.cfg) > compute_schedule['budget']):
            raise ValueError('matched-compute grid/budget invariant')
        if target_quality:
            if report['consumed_steps']*flops(train.cfg) > plan['maximum_training_flops']:
                raise ValueError('target-study training budget invariant')
            hit = targetstudy.first_crossing(report['evaluations'], config['arm'])
            if hit is not None:
                if hit != report['evaluations'][-1] or hit['step'] != train.step or hit['state_hash'] != report['last_checkpoint']['state_hash']:
                    raise ValueError('training continued beyond selected target crossing')
                report['target_status'] = 'attained'
            elif train.step == plan['steps'] and [e['step'] for e in report['evaluations']] == evaluation_steps:
                report['target_status'] = 'right_censored'
            else: raise ValueError('target-study ended before its declared stop/cap')
        report['status'] = 'complete'
    except BaseException as exc:
        actual = monitor.error if monitor and monitor.error else exc
        report['status'] = 'censored' if isinstance(actual, (MemoryError, TimeoutError)) else ('interrupted' if isinstance(actual, KeyboardInterrupt) else 'failed')
        report['reason'] = type(actual).__name__ + ': ' + str(actual)
        traceback.print_exc()
    finally:
        if train:
            if report['status'] == 'complete':
                train.close()
                # STOP frames are included in the final coordinator sender count.
                report['communication'] = communication(train, report['inspection'], old_communication)
            else: train.close(abort=True)
            report['rounds_completed'] = train.round
            report['logical_tensor_bytes'] = train.round*sum(8*len(hs)*math.prod(train.cfg['shapes'][n]) for n, hs in train.cfg['holders'].items())
            report['estimated_training_flops'] = report['consumed_steps']*flops(train.cfg)
            report['training_target_exposures'] = report['consumed_steps']*1024
            # Within this capped screen the stream never reaches its first epoch boundary.
            report['unique_training_segments'] = min(report['consumed_steps']*8, 84888)
        if monitor:
            try: monitor.close()
            except BaseException as exc:
                report['status'], report['reason'] = 'censored', type(exc).__name__+': '+str(exc)
            report['resources'] = report.get('previous_resources', [])+monitor.samples
            report['max_sampled_aggregate_rss_upper_bound'] = max((s['aggregate_rss_upper_bound'] for s in report['resources']), default=0)
            report['max_sampled_host_occupied_bytes'] = max((s['host_occupied_bytes'] for s in report['resources']), default=0)
        report['elapsed_seconds'] = time.monotonic()-start
        report['accounting_complete'] = report['status'] == 'complete' and prior_accounting_complete
        if not report['accounting_complete']:
            report['accounting_limitation'] = 'Failed/killed processes may have sent traffic after last completed inspection; retained bytes are a lower bound and cannot support a savings claim. Requested partial rounds remain charged in consumed_steps.'
        report['memory_limitations'] = 'RSS sums are conservative shared-page-double-counting upper bounds, sampled every0.5sec; host occupancy includes unrelated apps. Probe native allocator traces cover initialization/firstlocalround/allreduce phases and evaluator snapshots, not every localstep; explicit Python frame buffer observations are additional. No complete peak-live tensor or joint-memory claim.'
        if flop_matched or target_quality:
            report['memory_limitations'] = 'RSS sums sampled every0.5sec can double-count shared pages; their maximum is not a temporal peak upper bound. Host occupancy includes unrelated apps. No native profiling or joint-memory claim in this addendum.'
        if target_quality:
            if not report['accounting_complete']: report['target_status'] = 'incomplete'
            report['completed_stop_elapsed_seconds'] = report['elapsed_seconds']
        report['estimated_evaluation_flops'] = sum(e['estimated_forward_flops'] for e in report['evaluations']+report.get('discarded_evaluations', []))
        if (out/'rounds.jsonl').exists(): report['round_log_sha256'] = sha256((out/'rounds.jsonl').read_bytes()).hexdigest()
        write(report_path, report); finish_run(attempt_id, report)
    return 0 if report['status'] == 'complete' else 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', required=True, choices=['R', 'O', 'D8', 'D32', 'C1', 'C8', 'C32', 'A32'])
    parser.add_argument('--stage', required=True, choices=['resource', 'tuning', 'confirmation', 'ablation', 'diagnosis', 'probe'])
    parser.add_argument('--steps', type=int, required=True); parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--lr', type=float, choices=[.0003, .001], default=.001)
    parser.add_argument('--coverage', type=float, choices=[.5, .75, 1.], default=None)
    parser.add_argument('--concurrent', action='store_true'); parser.add_argument('--resume-id')
    args = parser.parse_args()
    if args.coverage is None: args.coverage = .5 if args.arm.startswith(('O', 'C', 'A')) else 1.
    return run(args)


if __name__ == '__main__': raise SystemExit(main())

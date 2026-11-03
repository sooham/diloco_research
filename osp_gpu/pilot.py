"""Operator-driven pilot commands. Nothing here rents, provisions, or bills hardware."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import torch
from osp_training.data import Stream
from osp_training.engine import Training
from osp_training.phase5 import communication
from .contract import ROOT, DIRECTORY, matrix, write, flops, verify_data, verify_freeze
from .guard import locked, reserve, finish, reconcile, supervise
from .runtime import ProcessTraining, setup, provenance


def preflight(gpus):
    if gpus not in (1, 4): raise ValueError('pilot supports 1 or 4 GPUs')
    if not torch.cuda.is_available() or torch.cuda.device_count() != gpus:
        raise ValueError('exact requested visible CUDA GPU count required')
    if sys.version_info[:3] != (3, 12, 12) or str(torch.__version__) != '2.9.1+cu126':
        raise ValueError('use the pinned Python3.12/Torch2.9.1+cu126 environment')
    devices = []
    for i in range(gpus):
        p = torch.cuda.get_device_properties(i)
        if p.total_memory < 22*1024**3: raise ValueError('less than conservative 24GB-class GPU memory')
        devices.append({'index': i, 'name': p.name, 'total_memory_bytes': p.total_memory,
                        'compute_capability': [p.major, p.minor]})
        free, _ = torch.cuda.mem_get_info(i)
        devices[-1]['free_memory_bytes'] = free
        if free < 20*1024**3: raise ValueError('expected an idle GPU with at least20GiB free')
    meminfo = dict(line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines())
    available = int(meminfo['MemAvailable'].split()[0])*1024
    # Respect a container's cgroup-v2 allocation, when available.
    limit_path=Path('/sys/fs/cgroup/memory.max'); current_path=Path('/sys/fs/cgroup/memory.current')
    if limit_path.exists() and limit_path.read_text().strip() != 'max':
        available=min(available,int(limit_path.read_text())-int(current_path.read_text()))
    disk=shutil.disk_usage(ROOT).free
    if available < (40 if gpus == 1 else 180)*1024**3: raise ValueError('insufficient available host RAM for frozen candidate')
    if disk < 30*1024**3: raise ValueError('at least30GiB free workspace storage required')
    commands = {}
    for label, args in [('nvidia_smi', ['nvidia-smi', '-q']), ('topology', ['nvidia-smi', 'topo', '-m']),
                        ('p2p_topology', ['nvidia-smi', 'topo', '-p2p', 'r'])]:
        result = subprocess.run(args, text=True, capture_output=True, timeout=15)
        commands[label] = {'returncode': result.returncode, 'stdout': result.stdout, 'stderr': result.stderr}
    installed=subprocess.run([sys.executable,'-m','pip','freeze'],capture_output=True,text=True,check=True,timeout=15).stdout
    return {'runtime': provenance(), 'devices': devices, 'commands': commands, 'pip_freeze':installed,
            'available_host_memory_bytes':available, 'free_workspace_bytes':disk,
            'p2p_access': [[i == j or torch.cuda.can_device_access_peer(i,j) for j in range(gpus)] for i in range(gpus)],
            'nccl_build_available': torch.distributed.is_nccl_available(),
            'nccl_version': list(torch.cuda.nccl.version()) if torch.distributed.is_nccl_available() else None,
            'nccl_collective_tested': False, 'transport': 'GPU compute, CPU-staged AF_UNIX peer frames',
            'gpu_numerics_passed': False, 'rental_stopped': False}


def same_states(left, right, *, exact):
    """Compare actual full local optimizer states, not just released weights."""
    for i in range(4):
        a = torch.load(Path(left)/f'worker-{i}.pt', weights_only=True, map_location='cpu')
        b = torch.load(Path(right)/f'worker-{i}.pt', weights_only=True, map_location='cpu')
        for key in ('parameters', 'x', 'b'):
            if set(a[key]) != set(b[key]): raise ValueError('state ownership mismatch')
            for n in a[key]: torch.testing.assert_close(a[key][n], b[key][n], rtol=0 if exact else 1e-4, atol=0 if exact else 1e-5)
        if a['optimizer']['param_groups'] != b['optimizer']['param_groups']: raise ValueError('optimizer settings mismatch')
        if set(a['optimizer']['state']) != set(b['optimizer']['state']): raise ValueError('optimizer ownership mismatch')
        for n, state in a['optimizer']['state'].items():
            for key, value in state.items():
                torch.testing.assert_close(value, b['optimizer']['state'][n][key], rtol=0 if exact or key == 'step' else 1e-4,
                                           atol=0 if exact or key == 'step' else 1e-5)


def stage_a(spec, data_root, output):
    setup('cpu')
    reference = Training('lm', 'C8', 7, .001)
    stream = Stream('lm', 7, data_root)
    for _ in range(16): reference.advance(stream.next())
    cpu = output/'cpu-reference'; reference.save(cpu, {})
    del reference, stream
    args = dict(kind='lm', arm='C8', seed=7, lr=.001, data_root=data_root,
                devices=['cuda:0']*4, concurrent=False, timeout=180)
    with ProcessTraining(**args, run_id='A-uninterrupted') as train:
        train.advance(); train.advance(); train.save(output/'uninterrupted', {})
        inspection = train.inspect()
    with ProcessTraining(**args, run_id='A-restart') as train:
        train.advance(); train.save(output/'interrupted', {})
    with ProcessTraining(**args, run_id='A-resumed', checkpoint=output/'interrupted') as train:
        train.advance(); train.save(output/'resumed', {})
    same_states(cpu, output/'uninterrupted', exact=False)
    same_states(output/'uninterrupted', output/'resumed', exact=True)
    return {'id': spec['id'], 'stage': 'A', 'spec':spec, 'status': 'complete', 'steps': 16, 'total_gpu_updates': 32,
            'checkpoint':'uninterrupted', 'proof_checkpoints':['cpu-reference','uninterrupted','resumed'],
            'freeze_sha256':sha256((DIRECTORY/'freeze.json').read_bytes()).hexdigest(),
            'cpu_gpu_rtol': 1e-4, 'cpu_gpu_atol': 1e-5, 'same_backend_resume_exact': True,
            'cpu_gpu_state_agreement': True, 'memory': {k:v['profile'] for k,v in inspection.items()},
            'runtime': provenance(), 'hardware_gate_passed': True, 'accounting_complete': False,
            'purpose': 'correctness fixture; no communication savings or training result'}


def run_child(spec, data_root, output, resume=False):
    output.mkdir(parents=True, exist_ok=True)
    if spec['stage'] == 'A':
        write(output/'report.json', stage_a(spec, data_root, output)); return
    stopped = False
    def request_stop(signum, frame):
        nonlocal stopped
        stopped = True
    for sig in (signal.SIGINT, signal.SIGTERM): signal.signal(sig, request_stop)
    report_path = output/'report.json'
    prior = json.loads(report_path.read_text()) if resume else None
    if resume and (prior['status'] != 'paused' or prior['spec'] != spec): raise ValueError('resume report/config mismatch')
    checkpoint = output/prior['checkpoint'] if prior else None
    report = prior or {'id': spec['id'], 'stage': spec['stage'], 'spec': spec,
                      'evaluations': [], 'disk_bytes_written': 0, 'elapsed_child_seconds': 0.,
                      'status': 'running', 'accounting_complete': True, 'sessions': 0}
    report['sessions'] += 1
    report['freeze_sha256'] = sha256((DIRECTORY/'freeze.json').read_bytes()).hexdigest() if spec['stage'] != 'fixture' else None
    before = time.monotonic(); train = None
    previous = prior.get('communication') if prior else None
    train_seconds = report.get('training_seconds_sum_workers', 0.)
    sync_seconds = report.get('synchronization_seconds', 0.)
    args = dict(kind=spec['kind'], arm=spec['arm'], seed=7, lr=.001, model_size=spec['model_size'],
                devices=spec['devices'], data_root=data_root, concurrent=True, timeout=180,
                compute_schedule=spec.get('compute_schedule'), run_id=spec['id'], checkpoint=checkpoint)
    try:
        setup('cpu')
        train = ProcessTraining(**args)
        if prior and prior['state_hash'] != train.state_hash(): raise ValueError('resume durable state/report skew')
        seen = {r['step'] for r in report['evaluations']}
        while True:
            if train.step in spec['evaluation_steps'] and train.step not in seen:
                metrics = train.evaluate('monitor' if spec['kind'] == 'lm' else 'validation')
                inspection = train.inspect()
                metrics.update(estimated_training_flops=train.step*flops(train.cfg) if spec['kind'] == 'lm' else None,
                               training_target_bytes=train.step*1024 if spec['kind'] == 'lm' else None,
                               communication=communication(train, inspection, previous),
                               elapsed_seconds=report['elapsed_child_seconds']+time.monotonic()-before)
                d=128 if spec['model_size'] == 'tiny' else 512
                metrics['estimated_evaluation_flops'] = metrics['target_count']*(6*(24*d*d+4*128*d)+2*d*256) if spec['kind'] == 'lm' else None
                report['evaluations'].append(metrics); seen.add(train.step)
            pause = stopped or (not resume and spec.get('planned_pause_step') == train.step)
            if train.step >= spec['steps'] or pause: break
            result = train.advance()
            train_seconds += sum(v['seconds'] for v in result['workers'].values())
            sync_seconds += result['synchronization_seconds']
            # Intermediate reports preserve a lower bound if a worker/host dies.
            report.update(status='running', steps=train.step, accounting_complete=False)
            write(report_path, report)
        checkpoint = output/f'checkpoint-{train.step}'
        record = train.save(checkpoint, {'report_id': spec['id'], 'sessions': report['sessions']})
        report['disk_bytes_written'] += sum(v['bytes'] for v in record['files'].values())+(checkpoint/'complete.json').stat().st_size
        inspection = train.inspect()
        # Close sends measured STOP frames; reuse the latest inspection after close.
        train.close(); report['communication'] = communication(train, inspection, previous)
        expected_payload = train.round*train.cfg['training_payload_bytes_per_round']
        actual_payload = report['communication']['payload_by_category'].get('training_tensor', 0)
        if actual_payload != expected_payload: raise ValueError('actual training payload counter disagrees with holder formula')
        memory = report.get('memory', {})
        staging = report.get('peer_tensor_staging_only', {'d2h_tensor_bytes':0,'h2d_tensor_bytes':0,'seconds':0.})
        for peer, info in inspection.items():
            memory[peer] = {k:max(v,memory.get(peer,{}).get(k,0)) for k,v in info['profile'].items()}
            for key,value in info['stats'].get('peer_tensor_staging_only',{}).items(): staging[key] += value
        report.update(status='complete' if train.step >= spec['steps'] else 'paused', steps=train.step,
                      state_hash=record['state_hash'], checkpoint=checkpoint.name,
                      accounting_complete=True, hardware_gate_passed=True,
                      config=train.cfg, memory=memory, peer_tensor_staging_only=staging,
                      inventory={k:v['inventory'] for k,v in inspection.items()},
                      expected_training_payload_bytes=expected_payload,
                      training_seconds_sum_workers=train_seconds, synchronization_seconds=sync_seconds,
                      elapsed_child_seconds=report['elapsed_child_seconds']+time.monotonic()-before,
                      estimated_training_flops=train.step*flops(train.cfg) if spec['kind'] == 'lm' else None,
                      training_target_bytes=train.step*1024 if spec['kind'] == 'lm' else None,
                      unique_training_segments=train.step*8 if spec['kind'] == 'lm' else None)
        write(report_path, report); train = None
    except BaseException as exc:
        report.update(status='failed', accounting_complete=False, error=repr(exc))
        write(report_path, report)
        raise
    finally:
        if train: train.close(abort=True)


def expected_spec(row):
    return {**row,'devices':['cuda:0']*4 if row['stage']=='A' else [f'cuda:{i}' for i in range(4)]}


def binding(spec, data_root):
    from osp_training.engine import canonical
    return {'freeze_sha256':sha256((DIRECTORY/'freeze.json').read_bytes()).hexdigest(),
            'spec_sha256':sha256(canonical(spec)).hexdigest(), 'dataset_hash':verify_data(data_root)}


def artifact_hashes(output, report):
    paths=[output/'report.json', output/'spec.json']
    for name in report.get('proof_checkpoints',[report['checkpoint']]):
        if Path(name).name != name: raise ValueError('checkpoint must be relative to its run')
        checkpoint=output/name; record=json.loads((checkpoint/'complete.json').read_text())
        paths.append(checkpoint/'complete.json')
        for filename, info in record['files'].items():
            if Path(filename).name != filename: raise ValueError('invalid checkpoint file name')
            path=checkpoint/filename; digest=info if isinstance(info,str) else info['hash']
            if sha256(path.read_bytes()).hexdigest() != digest: raise ValueError('checkpoint artifact hash mismatch')
            paths.append(path)
    return {str(p.relative_to(output)):sha256(p.read_bytes()).hexdigest() for p in paths}


def validate_completed(root, row, data_root, *, paused=False):
    ledger=json.loads((root/'ledger.json').read_text()); entry=ledger['attempts'][row['id']]
    status='paused' if paused else 'complete'; last=entry['sessions'][-1]
    if entry['status'] != status or last.get('exit_code') != 0: raise ValueError('supervisor gate not complete')
    output=root/row['id']; report=json.loads((output/'report.json').read_text())
    if (report['status'] != status or not report.get('hardware_gate_passed')
            or report['spec'] != expected_spec(row) or entry['binding'] != binding(report['spec'],data_root)
            or report['freeze_sha256'] != entry['binding']['freeze_sha256']):
        raise ValueError('source/config/technical gate mismatch')
    if last.get('artifacts') != artifact_hashes(output,report): raise ValueError('durable gate artifacts changed')
    return report


def validate_child(root, spec, data_root):
    row=next((r for r in matrix()['rows'] if r['id']==spec['id']),None)
    if not row or spec != expected_spec(row): raise ValueError('child spec differs from frozen allocation')
    ledger=json.loads((root/'ledger.json').read_text()); entry=ledger['attempts'][spec['id']]
    session=entry['sessions'][-1]
    if (entry['status'] != 'running' or session['status'] != 'running'
            or session['supervisor_pid'] != os.getppid() or entry['binding'] != binding(spec,data_root)
            or time.time() > session['started_unix']+session['reserved_seconds']):
        raise ValueError('child needs an active, matching supervisor reservation')


def launch(root, stage, data_root, resume_id=None):
    verify_freeze(); verify_data(data_root)
    root = Path(root).resolve(); root.mkdir(parents=True, exist_ok=True)
    rows = [r for r in matrix()['rows'] if r['stage'] == stage and (not resume_id or r['id'] == resume_id)]
    if not rows: raise ValueError('unknown allocation')
    with locked(root):
        if stage in ('B', 'C'):
            prerequisites = [r for r in matrix()['rows'] if r['stage'] in ('A',) + (('B',) if stage == 'C' else ())]
            for row in prerequisites:
                validate_completed(root,row,data_root)
        hardware = preflight(rows[0]['gpu_count'])
        write(root/f'preflight-{stage}.json', hardware)
        for row in rows:
            ledger=json.loads((root/'ledger.json').read_text()) if (root/'ledger.json').exists() else {'attempts':{}}
            entry=ledger['attempts'].get(row['id'])
            if entry and entry['status']=='complete':
                validate_completed(root,row,data_root); continue
            if resume_id: validate_completed(root,row,data_root,paused=True)
            output = root/row['id']; output.mkdir(exist_ok=True)
            spec = expected_spec(row)
            write(output/'spec.json', spec)
            resuming = bool(resume_id)
            while True:
                seconds, session = reserve(root, row, resume=resuming, binding=binding(spec,data_root))
                command = [sys.executable, '-m', 'osp_gpu.pilot', '_child', '--root', str(root), '--id', row['id'], '--data-root', str(data_root)]
                if resuming: command.append('--resume')
                result = supervise(command, output/f'session-{session}.log', seconds,
                                   (32 if stage == 'A' else 160)*1024**3)
                report_path = output/'report.json'
                report = json.loads(report_path.read_text()) if report_path.exists() else {}
                status = report.get('status') if result['exit_code'] == 0 else 'failed'
                if status not in ('complete', 'paused'): status = 'failed'
                if status == 'failed':
                    report.update(id=row['id'],status='failed',accounting_complete=False,hardware_gate_passed=False,
                                  supervisor_failure=result)
                    write(report_path,report)
                else: result['artifacts']=artifact_hashes(output,report)
                finish(root, row['id'], result, status)
                if status == 'failed':
                    raise RuntimeError('pilot stopped; collect logs and terminate rental; no automatic retry: '+row['id'])
                if status == 'paused' and row.get('planned_pause_step') and not result['stop_requested']:
                    resuming = True; continue
                if status == 'paused': return
                break


def dry_run(root):
    """Same child/supervisor/report path on two residual updates; no LM run."""
    root = Path(root).resolve(); root.mkdir(parents=True, exist_ok=True)
    base = {'stage': 'fixture', 'kind': 'residual', 'arm': 'C1', 'model_size': 'tiny', 'steps': 2,
            'evaluation_steps': [0,1,2], 'devices': ['cpu']*4, 'compute_schedule': None}
    summaries = []
    for run_id in ('fixture-uninterrupted', 'fixture-resumed'):
        output = root/run_id; output.mkdir()
        spec = {**base, 'id': run_id, 'planned_pause_step': 1 if run_id.endswith('resumed') else None}
        write(output/'spec.json', spec)
        for session in range(1, 3 if spec['planned_pause_step'] else 2):
            command = [sys.executable, '-m', 'osp_gpu.pilot', '_child', '--root', str(root), '--id', run_id, '--fixture']
            if session == 2: command.append('--resume')
            result = supervise(command, output/f'session-{session}.log', 60, 8*1024**3)
            if result['exit_code'] != 0: raise RuntimeError('fixture failed; see '+str(output))
            summaries.append(result)
    a = json.loads((root/'fixture-uninterrupted/report.json').read_text())
    b = json.loads((root/'fixture-resumed/report.json').read_text())
    same_states(root/'fixture-uninterrupted'/a['checkpoint'], root/'fixture-resumed'/b['checkpoint'], exact=True)
    if a['state_hash'] != b['state_hash']: raise ValueError('interrupted fixture diverged')
    if b['communication']['application_bytes'] <= a['communication']['application_bytes']:
        raise ValueError('restart costs were not carried forward')
    from .report import analyze
    analyze(root)
    result = {'status': 'passed', 'fixture': 'residual, two updates; not research evidence',
              'restart_exact': True, 'restart_bytes_preserved': True, 'sessions': summaries,
              'gpu_validated': False, 'runtime': provenance()}
    write(root/'local_validation.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('preflight','launch','dry-run','analyze','reconcile','_child'))
    parser.add_argument('--root', type=Path, default=ROOT/'.phase6')
    parser.add_argument('--data-root', type=Path, default=ROOT/'.phase4/data')
    parser.add_argument('--stage', choices=('A','B','C'))
    parser.add_argument('--gpus', type=int, choices=(1,4), default=1)
    parser.add_argument('--id'); parser.add_argument('--resume', action='store_true')
    parser.add_argument('--fixture', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    if args.command == 'preflight': write(args.root/f'preflight-{args.gpus}.json', preflight(args.gpus))
    elif args.command == 'launch':
        if not args.stage: parser.error('--stage required')
        if args.id and not args.resume: parser.error('--id is only used for an explicit clean resume')
        launch(args.root, args.stage, args.data_root, args.id if args.resume else None)
    elif args.command == 'dry-run': print(json.dumps(dry_run(args.root), indent=2))
    elif args.command == 'analyze':
        from .report import analyze
        analyze(args.root)
    elif args.command == 'reconcile':
        with locked(args.root): reconcile(args.root)
    else:
        if not args.id or Path(args.id).name != args.id: parser.error('simple --id required')
        spec = json.loads((args.root/args.id/'spec.json').read_text())
        if args.fixture:
            if (spec['kind'] != 'residual' or spec['steps'] != 2 or spec['devices'] != ['cpu']*4
                    or spec['arm'] != 'C1' or spec['model_size'] != 'tiny' or spec['stage'] != 'fixture'
                    or spec['evaluation_steps'] != [0,1,2] or spec.get('planned_pause_step') not in (None,1)):
                raise ValueError('only the bounded residual fixture bypasses pilot gates')
        else:
            verify_freeze(); verify_data(args.data_root); validate_child(args.root,spec,args.data_root)
        run_child(spec, args.data_root, args.root/args.id, args.resume)


if __name__ == '__main__': main()

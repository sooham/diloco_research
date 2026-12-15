"""Persistent machine clock, per-attempt bounds, telemetry and integrity checks."""
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import threading
import time

from ..metrics import evaluation_flops, training_flops, training_transfer_bytes
from ..run import resolve
from ..utils import file_hash, write
from .analysis import hit, reconcile
from .plan import P, digest, read, training_targets


def space(root, needed):
    free = shutil.disk_usage(root).free
    if free < needed + P['reserve_bytes']:
        raise OSError(f'insufficient storage: {free} free, need {needed} plus reserve')


def hardware():
    import torch
    def smi(*args):
        return subprocess.check_output(['nvidia-smi', *args], text=True, timeout=10)
    devices = smi('--query-gpu=name,uuid,pci.bus_id,memory.total,driver_version', '--format=csv,noheader')
    if (len(devices.splitlines()) != 4 or any('RTX 5090' not in s for s in devices.splitlines())
            or torch.cuda.device_count() != 4):
        raise ValueError('expected four visible RTX 5090s')
    return dict(devices=devices, topology=smi('topo', '-m'), cuda=torch.version.cuda,
                torch=str(torch.__version__), nccl=list(torch.cuda.nccl.version()),
                visible=os.environ.get('CUDA_VISIBLE_DEVICES'),
                revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip())


def sample(path, stop):
    query = 'uuid,utilization.gpu,power.draw,temperature.gpu,clocks.sm,clocks.mem,memory.used'
    with path.open('x') as log:
        while not stop.is_set():
            start = time.monotonic()
            row = dict(unix=time.time(), gpu_fields=query)
            try:
                rows = subprocess.check_output(['nvidia-smi', '--query-gpu='+query,
                    '--format=csv,noheader,nounits'], timeout=3, text=True)
                row['gpus'] = rows.splitlines()
                info = Path('/proc/meminfo').read_text().splitlines()
                row['host_kib'] = {s.split(':')[0]: int(s.split()[1]) for s in info
                                   if s.startswith(('MemTotal:', 'MemAvailable:'))}
                processes = {}
                for item in Path('/proc').glob('[0-9]*/stat'):
                    try:
                        fields = item.read_text().rsplit(')', 1)[1].split()
                        processes[int(item.parent.name)] = (int(fields[1]), int(fields[21]))
                    except (OSError, IndexError, ValueError):
                        continue
                tree = {os.getpid()}
                while children := {pid for pid, (parent, _) in processes.items() if parent in tree} - tree:
                    tree.update(children)
                row['tree_rss_bytes'] = sum(processes[p][1] for p in tree)*os.sysconf('SC_PAGE_SIZE')
            except (OSError, subprocess.SubprocessError) as error:
                row['error'] = str(error)
            print(json.dumps(row), file=log, flush=True)
            stop.wait(max(0., 1 - (time.monotonic()-start)))


@contextmanager
def allocation(root, bucket, name, seconds, *, telemetry=False):
    """Linux wall alarm also bounds preflight, child teardown and file verification."""
    path = root / 'attempts' / (name + '.json')
    if path.exists():
        raise ValueError(f'{name} already reserved, no fresh attempt')
    clock = read(root / 'clock.json')
    now = time.time()
    remaining = clock['deadline'] - now
    # A user-requested protocol replacement keeps its original deadline and
    # already consumed supervision time even when the outputs are overwritten.
    spent = clock.get('consumed_seconds', {}).get(bucket, 0)
    if not math.isfinite(spent) or spent < 0:
        raise ValueError('invalid consumed phase time')
    available = P['minutes'][bucket] * 60 - spent
    for record in path.parent.glob('*.json'):
        old = read(record)
        if old['status'] == 'running':
            raise ValueError(f'unsettled attempt {record}, inspect the supervisor and workers')
        if old['bucket'] == bucket:
            available -= old['elapsed']
    cap = min(seconds, remaining, available)
    if cap < 1 or now < clock['started'] or clock['deadline'] > clock['started'] + 81540:
        raise TimeoutError('study clock or phase allocation exhausted')

    def expired(*_):
        # Avoid network libraries mistaking a study deadline for a retryable I/O timeout.
        raise RuntimeError(f'{name} exceeded its machine allocation')

    entry = dict(bucket=bucket, started=now, limit=cap, status='running')
    write(path, entry)
    start = time.monotonic()
    handler = signal.signal(signal.SIGALRM, expired)
    stop = threading.Event()
    thread = None
    print(f'{name}  {cap:.1f}s maximum', flush=True)
    try:
        signal.setitimer(signal.ITIMER_REAL, cap)
        if telemetry:
            thread = threading.Thread(target=sample, args=(path.with_suffix('.jsonl'), stop), daemon=True)
            thread.start()
        yield entry
        entry['status'] = 'complete'
    except BaseException as exc:
        entry.update(status='incomplete', reason=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, handler)
        stop.set()
        if thread:
            thread.join(timeout=4)
        entry['elapsed'] = time.monotonic() - start
        write(path, entry)


def check_monitor(cfg, metric):
    targets = cfg['evaluation_segments'] * cfg['model']['block_size']
    if (metric['split'] != 'monitor' or metric['target_count'] != targets
            or metric['target_unit'] != 'token' or not math.isfinite(metric['loss'])):
        raise ValueError('invalid full-model monitor result')
    if cfg['coverage'] < 1:
        rank = P['evaluation']['partial_model_rank']
        missing = [i for i, group in enumerate(cfg['block_holders']) if rank not in group]
        if (metric.get('monitor_rank') != rank or metric.get('device') != cfg['devices'][rank]
                or metric.get('monitor_missing_blocks') != missing
                or metric.get('diagnostic_target_count') != targets):
            raise ValueError('invalid single-rank reconstruction')


def check_training_cost(cfg, row, steps):
    if (row['estimated_training_flops'] != training_flops(cfg, steps)
            or row['training_targets'] != training_targets(cfg, steps)
            or row['modeled_training_transfer_bytes'] != training_transfer_bytes(cfg, steps)):
        raise ValueError('training budget does not match the completed steps and rounds')


def checked_report(root, name, spec, data_hash, *, verify_files=False):
    """Bind results to exact source, data, seed, steps, observation grid and counters."""
    path = root / 'runs' / name
    ledger = read(path / 'ledger.json')
    report = read(path / 'report.json')
    _, cfg, _ = resolve(spec)
    cfg['data_hash'] = data_hash
    binding = digest(dict(spec=spec, config=cfg))
    if (ledger['status'] != 'complete' or report['status'] != 'complete' or report['communication_is_lower_bound']
            or ledger['binding'] != binding or report['binding'] != binding or ledger['spec'] != spec
            or read(path / 'run.json') != spec or report['config'] != cfg
            or ledger['report_hash'] != file_hash(path / 'report.json')):
        raise ValueError(f'{name} has incomplete or changed evidence')
    limits = spec['run']
    steps, evaluations = report['steps'], report['evaluations']
    q = limits['quality_target']
    first = hit(evaluations, q) if q is not None else None
    if (steps != (first['step'] if first else limits['steps']) or steps > limits['steps']
            or report['quality_target_attained'] != bool(first)
            or report['round'] != steps//cfg['H']
            or [e['step'] for e in evaluations] != list(range(0, steps+1, limits['evaluation_interval']))):
        raise ValueError(f'{name} invalid stopping point or missing observations')
    for count, e in enumerate(evaluations, 1):
        check_monitor(cfg, e)
        check_training_cost(cfg, e, e['step'])
        if e['estimated_evaluation_flops'] != evaluation_flops(cfg, e['target_count']):
            raise ValueError(f'{name} invalid observation')
        reconcile(cfg, e['communication'], e['step']//cfg['H'], count)
    check_training_cost(cfg, report, steps)
    reconcile(cfg, report['communication'], report['round'], len(evaluations))
    checkpoint = path / f'checkpoint-{steps}'
    record = read(checkpoint / 'complete.json')
    if (report['checkpoint'] != checkpoint.name or report['checkpoint_manifest_hash'] != file_hash(checkpoint / 'complete.json')
            or record['config'] != cfg or record['step'] != steps or set(record['files']) != {f'worker-{i}.pt' for i in range(4)}):
        raise ValueError('checkpoint metadata changed')
    if verify_files:
        for filename, info in record['files'].items():
            if file_hash(checkpoint / filename) != info['hash']:
                raise ValueError(f'{checkpoint / filename} changed')
    report['wall_seconds'] = ledger['seconds'] + report['data_verification_seconds']
    return report


def project(root, name, probe, report, screens):
    """Extrapolate local updates and syncs separately, avoiding a cold-start multiplier."""
    rows = [json.loads(s) for s in (root / 'runs' / name / 'rounds.jsonl').read_text().splitlines()]
    if len(rows) != P['stage_a']['probe_rounds']:
        raise ValueError('insufficient timing samples')
    warm = rows[1:]
    local = sum(r['round_wall_seconds'] - r['synchronization_seconds'] for r in warm)/len(warm)/probe['H']
    sync = sum(r['synchronization_seconds'] for r in warm)/len(warm)
    evaluation = report['evaluations'][-1]['evaluation_seconds']
    estimates = {}
    for key in probe['predicts']:
        row = screens[key]
        estimate = (report['wall_seconds'] + (row['steps'] - report['steps'])*local
                    + (row['rounds'] - len(rows))*sync
                    + (row['steps']//P['evaluation']['interval'] - 1)*evaluation)
        estimates[key] = dict(seconds=estimate, fits=estimate <= row['seconds'])
    return dict(projected=estimates, local_seconds_per_step=local, sync_seconds=sync,
                warm_targets_per_second=probe['tokens_per_step']/(local + sync/probe['H']),
                peak_reserved=max(v['cuda_peak_reserved'] for v in report['resources'].values()))

"""Bounded job supervision and a persistent ledger for one configured experiment.

A failed allocation has no retry. Clean pauses can use only remaining time and
session slots. This ledger is independent of all historical study ledgers.
"""
from contextlib import contextmanager
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time
from .utils import file_hash, write


@contextmanager
def locked(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'ledger.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def reserve(root, spec, binding, resume=False, *, prepare_session=None):
    root = Path(root)
    path = root / 'ledger.json'
    if path.exists():
        ledger = json.loads(path.read_text())
        if ledger.get('format') != 4 or ledger.get('binding') != binding or ledger.get('spec') != spec:
            raise ValueError('ledger source/data/config mismatch; historical ledgers cannot be used')
        if not resume or ledger['status'] != 'paused':
            raise ValueError('allocation already used; only a clean pause may resume')
        if file_hash(root / 'report.json') != ledger['report_hash']:
            raise ValueError('paused report was changed')
    else:
        if resume:
            raise ValueError('cannot resume an absent allocation')
        if any(p.name != 'ledger.lock' for p in root.iterdir()):
            raise ValueError('a fresh run requires an empty output directory')
        ledger = {'format': 4, 'spec': spec, 'binding': binding, 'status': 'new', 'seconds': 0.0, 'sessions': []}
    limits = spec['run']
    if len(ledger['sessions']) >= limits['max_sessions']:
        raise ValueError('session limit reached')
    remaining = limits['seconds'] - ledger['seconds']
    if remaining <= 0:
        raise ValueError('time budget exhausted')
    session = {'supervisor_pid': os.getpid(), 'started_unix': time.time(),
               'reserved_seconds': remaining, 'status': 'running'}
    # Optional logging setup can fail before any time or session is reserved.
    if prepare_session is not None:
        session = {**prepare_session(ledger['sessions']), **session}
    ledger['sessions'].append(session)
    ledger['status'] = 'running'
    write(root / 'run.json', spec)
    write(path, ledger)
    return remaining, len(ledger['sessions'])


def finish(root, result, status):
    root = Path(root)
    ledger = json.loads((root / 'ledger.json').read_text())
    if ledger['status'] != 'running':
        raise ValueError('session already settled')
    if status not in ('complete', 'paused', 'failed') or not math.isfinite(result['elapsed_seconds']) or result['elapsed_seconds'] < 0:
        raise ValueError('invalid session result')
    ledger['sessions'][-1].update(result, status=status, ended_unix=time.time())
    ledger['seconds'] += result['elapsed_seconds']
    ledger['status'] = status
    if (root / 'report.json').exists():
        ledger['report_hash'] = file_hash(root / 'report.json')
    write(root / 'ledger.json', ledger)


def reconcile(root):
    root = Path(root)
    ledger = json.loads((root / 'ledger.json').read_text())
    if ledger.get('format') != 4 or ledger['status'] != 'running':
        raise ValueError('no unsettled current-format allocation')
    pid = ledger['sessions'][-1]['supervisor_pid']
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        pass
    else:
        raise ValueError('supervisor may still be alive')
    charged = ledger['sessions'][-1]['reserved_seconds']
    finish(root, {'elapsed_seconds': charged, 'reason': 'lost_supervisor'}, 'failed')


def group_rss(pgid):
    if Path('/proc/self/stat').exists():
        total=0
        for path in Path('/proc').glob('[0-9]*/stat'):
            try:
                fields=path.read_text().rsplit(')',1)[1].split()
                if int(fields[2]) == pgid: total += int(fields[21])*os.sysconf('SC_PAGE_SIZE')
            except (FileNotFoundError, ProcessLookupError, PermissionError, ValueError, IndexError): pass
        return total
    result = subprocess.run(['ps', '-axo', 'pgid=,rss='], capture_output=True, text=True, check=True, timeout=2)
    return sum(int(v[1])*1024 for line in result.stdout.splitlines()
               if len(v := line.split()) == 2 and int(v[0]) == pgid)


def kill_group(process, sig):
    try: os.killpg(process.pid, sig)
    except ProcessLookupError: pass


def supervise(command, log_path, seconds, rss_cap):
    """Time includes interpreter/startup/evaluation/save/close; never tears down a rental."""
    start = time.monotonic(); peak = 0; reason = None; stopping = False
    process = None
    def request_stop(signum, frame):
        nonlocal stopping
        stopping = True
        if process and process.poll() is None: process.send_signal(signal.SIGTERM)
    old = {s: signal.signal(s, request_stop) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        with Path(log_path).open('w') as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            while process.poll() is None:
                elapsed = time.monotonic()-start
                peak = max(peak, group_rss(process.pid))
                if elapsed >= seconds or peak >= rss_cap:
                    reason = 'wall_timeout' if elapsed >= seconds else 'aggregate_rss_cap'
                    kill_group(process, signal.SIGKILL)
                    break
                time.sleep(.2)
            process.wait(timeout=5)
            # A controller crash must not leave grandchildren computing.
            kill_group(process, signal.SIGKILL)
    finally:
        if process:
            kill_group(process, signal.SIGKILL)
            process.wait(timeout=5)
        for sig, handler in old.items(): signal.signal(sig, handler)
    return {'elapsed_seconds': time.monotonic()-start, 'exit_code': process.returncode,
            'reason': reason, 'stop_requested': stopping, 'aggregate_rss_sampled_peak_bytes': peak,
            'rss_limit_bytes': rss_cap, 'rental_stopped': False}

"""Whole-process-group time/RSS guard and persistent non-resetting allocation ledger."""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time
from .contract import write, matrix, TOTAL_SECONDS


@contextmanager
def locked(root):
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    with (root/'ledger.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def reserve(root, row, *, resume=False, binding=None):
    """Caller holds locked(root). Reserve unspent time before starting anything."""
    path = Path(root)/'ledger.json'
    ledger = json.loads(path.read_text()) if path.exists() else {'matrix': matrix(), 'attempts': {}}
    if ledger['matrix'] != matrix(): raise ValueError('ledger matrix mismatch; no reset allowed')
    if any(a['status'] == 'running' for a in ledger['attempts'].values()):
        raise ValueError('unclean prior launch: reconcile the reserved time before continuing')
    entry = ledger['attempts'].get(row['id'])
    if entry is None:
        if resume: raise ValueError('cannot resume an absent attempt')
        entry = {'id': row['id'], 'status': 'new', 'seconds': 0.0, 'sessions': [], 'binding': binding}
        ledger['attempts'][row['id']] = entry
    elif not resume or entry['status'] != 'paused':
        raise ValueError('allocation already used; only a clean pause may resume')
    if entry.get('binding') != binding: raise ValueError('allocation binding changed')
    if len(entry['sessions']) >= row['max_sessions']: raise ValueError('session limit reached')
    remaining = min(row['seconds']-entry['seconds'], TOTAL_SECONDS-sum(a['seconds'] for a in ledger['attempts'].values()))
    if remaining <= 0: raise ValueError('time allocation exhausted')
    session = {'started_unix': time.time(), 'reserved_seconds': remaining, 'status': 'running', 'supervisor_pid': os.getpid()}
    entry['sessions'].append(session); entry['status'] = 'running'
    write(path, ledger)
    return remaining, len(entry['sessions'])


def finish(root, run_id, result, status):
    path = Path(root)/'ledger.json'; ledger = json.loads(path.read_text())
    entry = ledger['attempts'][run_id]; session = entry['sessions'][-1]
    if session['status'] != 'running': raise ValueError('session already settled')
    session.update(result, status=status, ended_unix=time.time())
    entry['seconds'] += result['elapsed_seconds']; entry['status'] = status
    write(path, ledger)


def reconcile(root):
    """An externally killed supervisor leaves unknown work; charge its whole reservation."""
    path = Path(root)/'ledger.json'; ledger = json.loads(path.read_text())
    for entry in ledger['attempts'].values():
        if entry['status'] != 'running': continue
        session = entry['sessions'][-1]
        session.update(status='lost_supervisor', elapsed_seconds=session['reserved_seconds'])
        entry['seconds'] += session['reserved_seconds']; entry['status'] = 'failed'
    write(path, ledger)
    return ledger


def group_rss(pgid):
    if Path('/proc/self/stat').exists():
        total=0
        for path in Path('/proc').glob('[0-9]*/stat'):
            try:
                fields=path.read_text().rsplit(')',1)[1].split()
                if int(fields[2]) == pgid: total += int(fields[21])*os.sysconf('SC_PAGE_SIZE')
            except (FileNotFoundError, ProcessLookupError): pass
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

"""Separate finite target-quality study ledger; historical budgets are never opened."""
from contextlib import contextmanager
import fcntl
import json
import os
import time
from .budget import ROOT

DIRECTORY = ROOT/'research/phase5_target'
LEDGER = DIRECTORY/'ledger.json'
PREPARATION_START = 1793726869 - 900
CAPS = {'lm_attempts': 9, 'active_seconds': 21600, 'run_seconds': 7200,
        'aggregate_rss_bytes': 10*1024**3, 'retries': 0}


@contextmanager
def ledger():
    if not LEDGER.exists(): raise ValueError('initialize the new study ledger before use')
    with LEDGER.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        data = json.loads(LEDGER.read_text())
        if data['study'] != 'phase5_target' or data['caps'] != CAPS: raise ValueError('new study ledger contract changed')
        yield data
        temp = LEDGER.with_suffix('.tmp')
        temp.write_text(json.dumps(data, indent=2, sort_keys=True)+'\n'); temp.replace(LEDGER)


def initialize():
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    data = {'version': 1, 'study': 'phase5_target', 'caps': dict(CAPS), 'attempts': [],
            'active_seconds_completed': 0., 'active_session_started': PREPARATION_START,
            'preparation_accounting': 'Explicit active sessions, initially from branch creation minus 900 seconds; all preparation, review, training and test time included. No residual-time subtraction.'}
    with LEDGER.open('x') as stream: stream.write(json.dumps(data, indent=2, sort_keys=True)+'\n')
    return data


def study_seconds(data):
    running = time.time()-data['active_session_started'] if data['active_session_started'] is not None else 0
    return data['active_seconds_completed']+running


def check_time():
    with ledger() as data:
        if data['active_session_started'] is None: raise ValueError('target study session is closed')
        if study_seconds(data) >= CAPS['active_seconds']: raise TimeoutError('six-hour target study cap')


def active(data):
    return any(a['status'] == 'running' or a.get('test_status') == 'running' for a in data['attempts'])


def open_session():
    with ledger() as data:
        if study_seconds(data) >= CAPS['active_seconds']: raise TimeoutError('six-hour target study cap')
        if data['active_session_started'] is None: data['active_session_started'] = time.time()


def close_session():
    with ledger() as data:
        if active(data): raise ValueError('cannot close during an active/unreconciled attempt or test')
        if data['active_session_started'] is not None:
            data['active_seconds_completed'] += time.time()-data['active_session_started']
            data['active_session_started'] = None
        data['charged_seconds_at_last_update'] = study_seconds(data)
        return data['charged_seconds_at_last_update']


def finish(attempt_id, report):
    with ledger() as data:
        attempt = next(a for a in data['attempts'] if a['id'] == attempt_id)
        for key in ('status', 'elapsed_seconds', 'steps_completed', 'consumed_steps', 'reason', 'target_status', 'test_status', 'test_reason'):
            if key in report: attempt[key] = report[key]
        attempt['finished_unix'] = time.time()
        data['charged_seconds_at_last_update'] = study_seconds(data)


def begin_test(attempt_id):
    check_time()
    with ledger() as data:
        if active(data): raise ValueError('active/unreconciled attempt or test')
        attempt = next(a for a in data['attempts'] if a['id'] == attempt_id)
        if attempt.get('test_status'): raise ValueError('test already attempted')
        if attempt['elapsed_seconds'] >= CAPS['run_seconds']: raise TimeoutError('two-hour attempt including test cap')
        attempt.update(test_status='running', test_started_unix=time.time(), pid=os.getpid())


def reconcile(attempt_id):
    """Dead processes consume their allocation; missing live counters stay incomplete."""
    with ledger() as data:
        attempt = next(a for a in data['attempts'] if a['id'] == attempt_id)
        testing = attempt.get('test_status') == 'running'
        if attempt['status'] != 'running' and not testing: raise ValueError('attempt is not active')
        try: os.kill(attempt['pid'], 0)
        except ProcessLookupError: pass
        else: raise ValueError('recorded process is still alive')
        path = DIRECTORY/'results'/f'{attempt_id}.json'
        if path.exists(): report = json.loads(path.read_text())
        else:
            # Reservation may survive a kill before the runner's first report write.
            # No source, model, state, observations or traffic were recorded then.
            report = {'id': attempt_id, 'config': {k: attempt[k] for k in
                      ('arm', 'stage', 'steps', 'seed', 'lr', 'coverage', 'concurrent', 'kind', 'fixed')},
                      'runtime_source': None, 'freeze_sha256': None, 'evaluations': [],
                      'unobserved_hard_interruption': True, 'accounting_complete': False,
                      'provenance_limitation': 'Killed after allocation but before initial report; no measured evidence retained.'}
        if testing:
            report.update(test_status='failed', test_reason='hard interruption during once-only test; no repeat',
                          elapsed_seconds=attempt['elapsed_seconds']+time.time()-attempt['test_started_unix'])
        else:
            report.update(status='failed', target_status='incomplete', accounting_complete=False,
                          reason='hard interruption: incomplete IPC accounting; full step cap charged; no resume',
                          elapsed_seconds=time.time()-attempt['started_unix'], consumed_steps=attempt['steps'])
        report.setdefault('steps_completed', 0)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, sort_keys=True)+'\n')
        for key in ('status', 'elapsed_seconds', 'steps_completed', 'consumed_steps', 'reason', 'target_status', 'test_status', 'test_reason'):
            if key in report: attempt[key] = report[key]
        data['charged_seconds_at_last_update'] = study_seconds(data)
        return dict(attempt)

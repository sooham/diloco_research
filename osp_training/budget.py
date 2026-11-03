"""Persistent study caps and macOS resource observations; no background service."""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import resource
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / 'research/phase4/ledger.json'
CAP = 10 * 1024**3


@contextmanager
def ledger():
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if LEDGER.exists():
            data = json.loads(LEDGER.read_text())
        else:
            # Conservatively include 15 minutes before branch creation in preparation.
            branch = float(subprocess.check_output(['git', 'reflog', '-1', '--format=%ct'], cwd=ROOT, text=True))
            data = {'version': 1, 'study_start_unix': branch - 900, 'preparation_accounting': 'Continuous wall time from 15 minutes before branch creation; conservatively includes review/idle time. Residual attempt time subtracted from LM study total.', 'lm_cap_seconds': 86400, 'residual_cap_seconds': 7200, 'attempts': []}
        if data['version'] == 1:
            data.update(version=2, active_seconds_completed=time.time()-data['study_start_unix'], active_session_started=time.time())
            data['preparation_accounting'] = 'Accumulate explicit active sessions; conservatively charge review/idle within sessions and initial15min before branch creation; subtract residual attempt durations. Close session between tasks.'
        yield data
        temp = LEDGER.with_suffix('.tmp')
        temp.write_text(json.dumps(data, indent=2, sort_keys=True) + '\n')
        os.replace(temp, LEDGER)


def study_seconds(data):
    residual = sum(a.get('elapsed_seconds', 0) for a in data['attempts'] if a['kind'] == 'residual')
    running = time.time() - data['active_session_started'] if data['active_session_started'] is not None else 0
    return max(0, data['active_seconds_completed'] + running - residual)


def reserve(config):
    kind, stage, arm, steps = (config[k] for k in ('kind', 'stage', 'arm', 'steps'))
    if kind == 'residual':
        if stage != 'sanity' or not 1 <= steps <= 128: raise ValueError('residual contract limit')
    else:
        if config['fixed']: raise ValueError('fixed batches are residual-only')
        allowed = {'resource': (32, ('R', 'O', 'D8')), 'tuning': (256, ('R', 'O', 'D8')), 'target': (2048, ('D8', 'D32'))}
        if stage not in allowed or steps != allowed[stage][0] or arm not in allowed[stage][1] or config['seed'] != 0:
            raise ValueError('Phase 4 LM contract limit')
    with ledger() as data:
        if data['active_session_started'] is None: data['active_session_started'] = time.time()
        if any(a['status'] == 'running' for a in data['attempts']): raise ValueError('another attempt is running or needs interrupted-run reconciliation')
        used = [a for a in data['attempts'] if a['kind'] == kind]
        if len(used) >= (8 if kind == 'residual' else 40): raise ValueError('attempt cap reached')
        if kind == 'residual' and sum(a.get('elapsed_seconds', 0) for a in used) >= 7200: raise ValueError('residual study time cap')
        if kind == 'lm' and study_seconds(data) >= 86400: raise ValueError('LM study time cap')
        same = [a for a in used if a['stage'] == stage and a['status'] == 'complete']
        if kind == 'lm' and any(a['arm'] == arm and a['lr'] == config['lr'] for a in same):
            raise ValueError('completed setting already has its allocated trial')
        if kind == 'lm' and stage == 'resource' and len(same) >= 3: raise ValueError('Phase4 resource allocation exhausted')
        if kind == 'lm' and stage == 'tuning' and len(same) >= 6: raise ValueError('Phase4 tuning allocation exhausted')
        if kind == 'lm' and stage == 'target' and len(same) >= 2: raise ValueError('Phase4 target allocation exhausted')
        number = len(data['attempts']) + 1
        attempt = dict(config, pid=os.getpid(), id=f'{number:02d}-{kind}-{stage}-{arm}', status='running', started_unix=time.time())
        data['attempts'].append(attempt)
        return attempt['id']


def finish(attempt_id, report):
    with ledger() as data:
        attempt = next(a for a in data['attempts'] if a['id'] == attempt_id)
        attempt.update({k: report[k] for k in ('status', 'elapsed_seconds', 'steps_completed', 'consumed_steps', 'reason')})
        attempt['finished_unix'] = time.time()
        data['lm_charged_seconds_at_last_update'] = study_seconds(data)



def open_session():
    with ledger() as data:
        if data['active_session_started'] is None: data['active_session_started'] = time.time()


def close_session():
    with ledger() as data:
        if any(a['status'] == 'running' for a in data['attempts']): raise ValueError('cannot close during an active attempt')
        if data['active_session_started'] is not None:
            data['active_seconds_completed'] += time.time() - data['active_session_started']
            data['active_session_started'] = None
        data['lm_charged_seconds_at_last_update'] = study_seconds(data)
        return data['lm_charged_seconds_at_last_update']


def reconcile(attempt_id):
    """Explicitly classify a dead process; charge wall time through reconciliation."""
    with ledger() as data:
        attempt = next(a for a in data['attempts'] if a['id'] == attempt_id)
        if attempt['status'] != 'running': raise ValueError('attempt is not running')
        try:
            os.kill(attempt['pid'], 0)
        except ProcessLookupError:
            pass
        else:
            raise ValueError('recorded process is still alive')
        if attempt.get('phase') == 5:
            # The last live sender counters/partial round cannot be reconstructed
            # after SIGKILL. Fail closed and consume the remaining step allowance.
            attempt.update(status='failed', reason='hard interruption: incomplete IPC accounting; full attempt step cap charged; cannot resume',
                           elapsed_seconds=attempt.get('previous_elapsed_seconds', 0)+time.time()-attempt['started_unix'],
                           consumed_steps=attempt['steps'])
            directory = 'phase5_flops' if attempt.get('addendum') == 'flop_matched' else 'phase5'
            report_path = ROOT / 'research' / directory / 'results' / (attempt_id+'.json')
            if report_path.exists():
                report = json.loads(report_path.read_text())
                report.update({k: attempt[k] for k in ('status', 'reason', 'elapsed_seconds', 'consumed_steps')})
                report['accounting_complete'] = False
                report_path.write_text(json.dumps(report, indent=2, sort_keys=True)+'\n')
            return dict(attempt)
        path = ROOT / '.phase4/runs' / attempt_id / 'steps.jsonl'
        rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
        consumed = len(rows)
        attempt.update(status='interrupted', reason='dead process explicitly reconciled',
                       elapsed_seconds=attempt.get('previous_elapsed_seconds', 0) + time.time()-attempt['started_unix'],
                       steps_completed=rows[-1]['step'] if rows else 0, consumed_steps=consumed)
        return dict(attempt)


def resume_attempt(attempt_id):
    with ledger() as data:
        if any(a['status'] == 'running' for a in data['attempts']): raise ValueError('another attempt remains active')
        attempt = next(a for a in data['attempts'] if a['id'] == attempt_id)
        if attempt.get('addendum') == 'flop_matched': raise ValueError('addendum has no retry/resume allocation')
        if attempt['status'] not in ('interrupted', 'censored'): raise ValueError('only interrupted/resource-censored attempts may resume')
        if attempt['elapsed_seconds'] >= 7200 or attempt.get('consumed_steps', 0) >= (128 if attempt['kind'] == 'residual' else 2048):
            raise ValueError('attempt budget exhausted')
        if data['active_session_started'] is None: data['active_session_started'] = time.time()
        if attempt['kind'] == 'lm' and study_seconds(data) >= 86400: raise ValueError('study budget exhausted')
        attempt.update(status='running', previous_elapsed_seconds=attempt['elapsed_seconds'], started_unix=time.time(), pid=os.getpid())
        return dict(attempt)


def host_sample():
    vm = subprocess.check_output(['vm_stat'], text=True)
    counters = {}
    for line in vm.splitlines()[1:]:
        if ':' in line:
            key, value = line.split(':', 1)
            counters[key] = int(value.strip().strip('.'))
    pressure = int(subprocess.check_output(['sysctl', '-n', 'kern.memorystatus_vm_pressure_level'], text=True))
    rss = int(subprocess.check_output(['ps', '-o', 'rss=', '-p', str(os.getpid())], text=True).strip()) * 1024
    page = int(vm.split('page size of ')[1].split(' bytes')[0])
    # Physical resident occupancy excluding free/speculative pages; compressed memory counted once.
    occupied = page * sum(counters.get(k, 0) for k in ('Pages active', 'Pages inactive', 'Pages wired down', 'Pages occupied by compressor'))
    return {'unix': time.time(), 'rss_bytes': rss, 'peak_process_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            'pressure_level': pressure, 'swapouts_pages': counters.get('Swapouts', 0), 'swapins_pages': counters.get('Swapins', 0),
            'host_occupied_bytes': occupied, 'page_size': page, 'source': 'macOS vm_stat, sysctl pressure, ps RSS, getrusage ru_maxrss bytes'}


class Guard:
    def __init__(self, start, kind, *, study_check=None):
        self.start, self.kind = start, kind
        self.study_check = study_check
        self.samples, self.last_check, self.swap_streak = [], 0.0, 0
        self.check(force=True)

    def check(self, force=False):
        now = time.monotonic()
        if now - self.start >= 7200: raise TimeoutError('two-hour attempt cap')
        if self.study_check is not None:
            self.study_check()
        else:
            with ledger() as data:
                if self.kind == 'lm' and study_seconds(data) >= 86400: raise TimeoutError('24-hour LM study cap')
                if self.kind == 'residual':
                    used = sum(a.get('elapsed_seconds', 0) for a in data['attempts'] if a['kind'] == 'residual' and a['status'] != 'running')
                    if used + now - self.start >= 7200: raise TimeoutError('two-hour residual study cap')
        if not force and now - self.last_check < 5: return
        sample = host_sample()
        if self.samples and sample['swapouts_pages'] > self.samples[-1]['swapouts_pages']:
            self.swap_streak += 1
        else: self.swap_streak = 0
        self.samples.append(sample); self.last_check = now
        if sample['rss_bytes'] >= CAP or sample['peak_process_rss_bytes'] >= CAP: raise MemoryError('10 GiB project process memory cap')
        if sample['pressure_level'] != 1: raise MemoryError('OS memory-pressure warning')
        if self.swap_streak >= 2: raise MemoryError('sustained system swapouts across two samples')

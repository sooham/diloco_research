"""One explicit recovery allocation around an unchanged, exact-source runtime."""
from argparse import Namespace
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from osp_training import targetbudget, targetstudy
from osp_training.engine import provenance

HERE = Path(__file__).resolve().parent
ORIGINAL = ROOT/'research/phase5_target'
FAILED_ID = '05-lm-targetquality-C32-s5'
ATTEMPT_ID = 'retry01-lm-targetquality-C32-s5'
CAPS = {'lm_attempts': 1, 'active_seconds': 7200, 'run_seconds': 7200,
        'aggregate_rss_bytes': 10*1024**3, 'retries': 0}
HISTORY = {'ledger.json': 'd411dcaa78ab9947e24b8b1a03574fca241507540ca2f67b4f559ddc2124463c',
           'freeze.json': 'a12e99ef82cb17a3880d4958a81295691d8ac2c99d6db319fba35af26825762a',
           'evidence_index.json': 'b893e29a46f083483bcd2f08fcd9cfe0f3919d2c10639172c0b7416309ce7da6'}
ANALYSIS = {'designation': 'user-authorized recovery amendment; seen seeds/corpus/holdout; original primary remains incomplete',
            'clean_retry': 'replace only the missing C32 seed5 row in a separate analysis; retain eight successful original endpoints',
            'rules': dict(targetstudy.ANALYSIS),
            'recovery_cost': 'failed-work plus clean-retry costs are lower bounds where interrupted traffic/evaluation work is unknown; no exact failure-inclusive byte pass',
            'determinism': 'compare loss and full-state hash at steps0,160,352 with original run; no extra training'}


def digest(path): return sha256(path.read_bytes()).hexdigest()


def check_history():
    for name, expected in HISTORY.items():
        if digest(ORIGINAL/name) != expected: raise ValueError('original target study changed: '+name)
    index = json.loads((ORIGINAL/'evidence_index.json').read_text())
    for relative, expected in index['artifacts'].items():
        if digest(ROOT/relative) != expected['sha256']: raise ValueError('original indexed artifact changed: '+relative)
    targetstudy.check_history()


def protocol():
    check_history()
    original = json.loads((ORIGINAL/'freeze.json').read_text())
    if original['runtime_source'] != provenance(): raise ValueError('frozen runtime/source changed')
    for relative, expected in original['runtime_source']['sources'].items():
        if digest(ROOT/relative) != expected: raise ValueError('original runtime source changed')
    failed = json.loads((ORIGINAL/'results'/f'{FAILED_ID}.json').read_text())
    if failed['status'] != 'censored' or failed['reason'] != 'MemoryError: OS memory-pressure warning': raise ValueError('wrong authorized failure')
    if targetstudy.allocation('C32') != original['allocations']['C32']: raise ValueError('allocation differs')
    if (digest(targetstudy.Q_PATH) != original['quality_target_sha256']
            or json.loads((ROOT/'.phase4/data/manifest.json').read_text())['hash'] != original['data_hash']
            or digest(ROOT/'.phase5/data/test_manifest.json') != original['seen_test_manifest_sha256']):
        raise ValueError('Q/data/test identity differs')
    return {'runtime_source': original['runtime_source'], 'wrapper_sha256': digest(Path(__file__)),
            'analysis_source_sha256': digest(HERE/'analysis.py'),
            'proposal_sha256': digest(HERE/'PROPOSAL.md'), 'history_sha256': dict(HISTORY),
            'original_reports': {p.name: digest(p) for p in sorted((ORIGINAL/'results').glob('*.json'))},
            'config': failed['config'], 'allocation': original['allocations']['C32'], 'caps': dict(CAPS),
            'quality_target_sha256': original['quality_target_sha256'], 'data_hash': original['data_hash'],
            'seen_test_manifest_sha256': original['seen_test_manifest_sha256'], 'analysis': json.loads(json.dumps(ANALYSIS)),
            'routing': 'explicit scoped orchestration only; unchanged numerical/runtime/checkpoint source; wrapper bound separately'}


def freeze():
    result = dict(protocol(), status='awaiting reviewer approval', created_unix=time.time())
    with (HERE/'freeze.json').open('x') as stream: stream.write(json.dumps(result, indent=2, sort_keys=True)+'\n')
    return result


def check_freeze():
    frozen = json.loads((HERE/'freeze.json').read_text())
    if frozen['status'] != 'approved': raise ValueError('retry needs reviewer approval')
    if any(frozen.get(k) != v for k, v in protocol().items()): raise ValueError('frozen retry wrapper/protocol changed')
    return frozen


def check_time():
    with targetbudget.ledger() as data:
        if data['active_session_started'] is None: raise ValueError('retry session is closed')
        if targetbudget.study_seconds(data) >= 7200: raise TimeoutError('two-hour retry study cap including preparation/review/test')


def open_session():
    with targetbudget.ledger() as data:
        if targetbudget.study_seconds(data) >= 7200: raise TimeoutError('two-hour retry study cap')
        if data['active_session_started'] is None: data['active_session_started'] = time.time()


def reserve(config):
    frozen = check_freeze(); open_session(); check_time()
    if config != frozen['config'] or config['arm'] != 'C32' or config['seed'] != 5: raise ValueError('only exact C32 seed5 retry authorized')
    with targetbudget.ledger() as data:
        if data['attempts']: raise ValueError('single retry allocation already consumed; no replacement')
        data['attempts'].append(dict(config, id=ATTEMPT_ID, phase=5, study='phase5_target_retry', status='running',
                                     pid=os.getpid(), started_unix=time.time()))
    out = ROOT/'.phase5_target/runs'/ATTEMPT_ID; out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(Path(__file__), out/'retry_wrapper.py')
    return ATTEMPT_ID


def preflight():
    from osp_training.budget import host_sample
    samples = [host_sample()]
    time.sleep(30)
    samples.append(host_sample())
    (HERE/'preflight.json').write_text(json.dumps(samples, indent=2, sort_keys=True)+'\n')
    if (any(s['pressure_level'] != 1 for s in samples)
            or samples[1]['swapouts_pages'] != samples[0]['swapouts_pages']):
        raise MemoryError('retry preflight requires two normal-pressure samples with unchanged swapouts')
    check_time()


@contextmanager
def routing():
    """Patch only parent orchestration names, with restoration even on errors.

    Spawned workers import the original modules and receive the original model
    config. No numerical, provenance, transport or checkpoint function changes.
    """
    changes = [(targetstudy, 'DIRECTORY', HERE), (targetstudy, 'reserve', reserve),
               (targetstudy, 'check_freeze', check_freeze), (targetbudget, 'DIRECTORY', HERE),
               (targetbudget, 'LEDGER', HERE/'ledger.json'), (targetbudget, 'CAPS', CAPS),
               (targetbudget, 'PREPARATION_START', 1793731810-900),
               (targetbudget, 'check_time', check_time), (targetbudget, 'open_session', open_session)]
    saved = [(module, name, getattr(module, name)) for module, name, _ in changes]
    try:
        for module, name, value in changes: setattr(module, name, value)
        yield
    finally:
        for module, name, value in reversed(saved): setattr(module, name, value)


def main():
    import argparse
    import torch
    parser = argparse.ArgumentParser(); parser.add_argument('action', choices=['init', 'freeze', 'run', 'test', 'analyze', 'close', 'reconcile'])
    args = parser.parse_args()
    torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
    if args.action != 'run': torch.set_num_interop_threads(1)
    with routing():
        if args.action == 'init':
            check_history(); result = targetbudget.initialize()
            with targetbudget.ledger() as ledger: ledger['amendment'] = 'phase5_target_retry: one user-authorized C32 seed5 restart'
        elif args.action == 'freeze': result = freeze()
        elif args.action == 'run':
            from osp_training.phase5 import run
            config = dict(check_freeze()['config']); config.pop('kind'); config.pop('fixed')
            open_session(); preflight()
            raise SystemExit(run(Namespace(**config, resume_id=None), target_quality=True))
        elif args.action == 'test':
            from osp_training.final_test import evaluate
            open_session(); result = evaluate(ATTEMPT_ID, target_quality=True)
        elif args.action == 'close': result = {'charged_active_seconds': targetbudget.close_session()}
        elif args.action == 'reconcile': result = targetbudget.reconcile(ATTEMPT_ID)
        else:
            from analysis import analyze
            result = analyze()
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    # The analysis module shares this orchestration context instead of importing
    # a second copy under the filename when this entry point is __main__.
    sys.modules['retry'] = sys.modules[__name__]
    main()

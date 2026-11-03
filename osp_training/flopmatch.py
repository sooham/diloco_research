"""Fixed six-attempt exploratory addendum; historical Phase 5 remains separate."""
from hashlib import sha256
import json
import math
import os
import time
from .budget import ROOT, ledger, study_seconds, open_session
from .engine import provenance
from .phase5 import flops
from .processes import configuration
from .study import Q_PATH, Q_HASH

BUDGET = 17894645301248
ORDER = [(1, 'C8'), (1, 'C32'), (2, 'C32'), (2, 'C8'), (3, 'C8'), (3, 'C32')]
DIRECTORY = ROOT/'research/phase5_flops'
ANALYSIS = {'designation': 'exploratory, already-seen official holdout; original result unchanged',
            'primary': 'C32 versus both retained D8 and D32; C8 secondary',
            'target_rule': 'two consecutive declared monitor-grid evaluations <= original Q; charge second',
            'quality_margin': .02, 'individual_guard': .04, 'upper_coefficient': 1.885618084,
            'byte_rule': 'median <= .8 and every ratio <1; censored comparators remain incomplete',
            'endpoint_selection': 'fixed allocation step only; no official test before parent endpoint gate'}
CAPS = {'lm_attempts': 40, 'prior_lm_attempts': 34, 'new_attempts': 6, 'active_seconds': 86400,
        'run_seconds': 7200, 'aggregate_rss_bytes': 10*1024**3, 'retries': 0}


def allocation(arm):
    if arm not in ('C8', 'C32'): raise ValueError('unallocated matched-compute arm')
    cfg = configuration('lm', arm, 1, .001, .5)
    per_step = int(flops(cfg)); interval = cfg['H']
    rounds = BUDGET // (interval*per_step)
    return {'H': interval, 'steps': rounds*interval, 'rounds': rounds,
            'compute_schedule': {'budget': BUDGET, 'per_step': per_step},
            'evaluation_steps': [interval*(k*BUDGET // (16*interval*per_step)) for k in range(17)]}


def baseline_files():
    result = []
    for path in sorted((ROOT/'research/phase5/results').glob('*.json')):
        row = json.loads(path.read_text()); cfg = row['config']
        if cfg['stage'] == 'confirmation' and cfg['arm'] in ('D8', 'D32'):
            if (row['status'] != 'complete' or row['steps_completed'] != 2048
                    or not row['accounting_complete'] or row.get('test_status') != 'complete'):
                raise ValueError('retained baseline endpoint incomplete')
            result.append({'path': str(path.relative_to(ROOT)), 'sha256': sha256(path.read_bytes()).hexdigest(),
                           'arm': cfg['arm'], 'seed': cfg['seed'], 'checkpoint': row['last_checkpoint']})
    if sorted((r['arm'], r['seed']) for r in result) != [(a, s) for a in ('D32', 'D8') for s in (1, 2, 3)]:
        raise ValueError('six unique retained D endpoints required')
    return result


def freeze():
    """Parent reviews then changes status to approved; this does not launch runs."""
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    path = DIRECTORY/'freeze.json'
    if path.exists(): raise ValueError('addendum freeze already exists')
    result = {'status': 'awaiting reviewer approval', 'runtime_source': provenance(), 'created_unix': time.time(),
              'training_flop_budget': BUDGET, 'order': [list(p) for p in ORDER],
              'allocations': {arm: allocation(arm) for arm in ('C8', 'C32')},
              'baseline_files': baseline_files(), 'quality_target_sha256': Q_HASH,
              'data_hash': json.loads((ROOT/'.phase4/data/manifest.json').read_text())['hash'],
              'original_freeze_sha256': sha256((ROOT/'research/phase5/freeze.json').read_bytes()).hexdigest(),
              'seen_test_manifest_sha256': sha256((ROOT/'.phase5/data/test_manifest.json').read_bytes()).hexdigest(),
              'proposal_sha256': sha256((ROOT/'research/phase5/FLOP_MATCHED_PROPOSAL.md').read_bytes()).hexdigest(),
              'analysis': dict(ANALYSIS), 'caps': dict(CAPS),
              'convention': 'unchanged phase5.flops; structural estimated training FLOPs, not hardware FLOPs; evaluation separate'}
    path.write_text(json.dumps(result, indent=2, sort_keys=True)+'\n')
    return result


def check_freeze():
    frozen = json.loads((DIRECTORY/'freeze.json').read_text())
    if frozen['status'] != 'approved' or frozen['runtime_source'] != provenance(): raise ValueError('addendum source needs review/freeze')
    if (frozen['training_flop_budget'] != BUDGET or frozen['order'] != [list(p) for p in ORDER]
            or frozen['allocations'] != {a: allocation(a) for a in ('C8', 'C32')}
            or frozen['baseline_files'] != baseline_files() or frozen['analysis'] != ANALYSIS
            or frozen['caps'] != CAPS): raise ValueError('frozen allocation/baseline/analysis changed')
    if (frozen['quality_target_sha256'] != Q_HASH or sha256(Q_PATH.read_bytes()).hexdigest() != Q_HASH
            or frozen['data_hash'] != json.loads((ROOT/'.phase4/data/manifest.json').read_text())['hash']):
        raise ValueError('frozen Q/data changed')
    for key, path in [('original_freeze_sha256', ROOT/'research/phase5/freeze.json'),
                      ('seen_test_manifest_sha256', ROOT/'.phase5/data/test_manifest.json'),
                      ('proposal_sha256', ROOT/'research/phase5/FLOP_MATCHED_PROPOSAL.md')]:
        if frozen[key] != sha256(path.read_bytes()).hexdigest(): raise ValueError('frozen protocol artifact changed')
    return frozen


def reserve(config):
    check_freeze()
    arm = config['arm']; plan = allocation(arm)
    expected = dict(kind='lm', stage='flopmatch', arm=arm, seed=config['seed'], lr=.001,
                    steps=plan['steps'], coverage=.5, fixed=False, concurrent=False)
    if config != expected or config['seed'] not in (1, 2, 3): raise ValueError('outside addendum allocation')
    with ledger() as data:
        used = [a for a in data['attempts'] if a['kind'] == 'lm']
        new = [a for a in used if a.get('addendum') == 'flop_matched']
        if any(a['status'] == 'running' for a in data['attempts']): raise ValueError('active/unreconciled attempt')
        if len(used) >= 40 or study_seconds(data) >= 86400: raise ValueError('study cap reached')
        if len(used) != 34+len(new) or len(new) >= 6 or ORDER[len(new)] != (config['seed'], arm):
            raise ValueError('fixed six-attempt order/allocation exhausted')
        if data['active_session_started'] is None: data['active_session_started'] = time.time()
        attempt_id = f"{len(data['attempts'])+1:02d}-lm-flopmatch-{arm}-s{config['seed']}"
        data['attempts'].append(dict(config, phase=5, addendum='flop_matched', id=attempt_id, status='running',
                                     pid=os.getpid(), started_unix=time.time()))
        return attempt_id


def to_quality(run):
    rows = [r for r in run['evaluations'] if r['split'] == 'monitor']
    grid = allocation(run['config']['arm'])['evaluation_steps']
    if [r['step'] for r in rows] != grid[:len(rows)]: raise ValueError('monitor evaluations differ from declared grid')
    if run['status'] != 'complete' or not run.get('accounting_complete'): return None
    q = json.loads(Q_PATH.read_text())['Q_nats_per_target_byte']
    for first, second in zip(rows, rows[1:]):
        if all(math.isfinite(r['loss']) and r['loss'] <= q for r in (first, second)): return second
    return None


def check_test_selection(report):
    frozen = check_freeze()
    digest = sha256((DIRECTORY/'freeze.json').read_bytes()).hexdigest()
    gate = json.loads((DIRECTORY/'test_gate.json').read_text())
    if gate['status'] != 'approved for once-only exploratory test' or gate['freeze_sha256'] != digest:
        raise ValueError('parent exploratory-test gate required')
    cfg = report['config']; plan = allocation(cfg['arm'])
    if (report.get('test_status') or report['status'] != 'complete' or not report.get('accounting_complete')
            or cfg['stage'] != 'flopmatch' or report.get('freeze_sha256') != digest
            or report['steps_completed'] != plan['steps'] or report['last_checkpoint']['step'] != plan['steps']
            or report['manifest']['compute_schedule'] != plan['compute_schedule']):
        raise ValueError('not a complete untested fixed exploratory endpoint')
    selected = [entry for entry in gate['selected_endpoints'] if entry['id'] == report['id']]
    expected = {'id': report['id'], 'step': plan['steps'], 'checkpoint': report['last_checkpoint']['path'],
                'state_hash': report['last_checkpoint']['state_hash']}
    if selected != [expected]: raise ValueError('checkpoint differs from parent selection')
    return frozen


def main():
    import argparse
    import torch
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['freeze', 'run', 'analyze', 'test'])
    parser.add_argument('--arm', choices=['C8', 'C32']); parser.add_argument('--seed', type=int, choices=[1, 2, 3])
    parser.add_argument('--id')
    args = parser.parse_args()
    if args.action != 'run':
        torch.set_num_threads(2); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
        if args.action == 'freeze': result = freeze()
        elif args.action == 'analyze':
            from .flopmatch_analysis import analyze
            result = analyze()
        else:
            if args.id is None: parser.error('test requires --id')
            from .final_test import evaluate
            open_session()
            result = evaluate(args.id, flop_matched=True)
        print(json.dumps(result), flush=True)
    else:
        if args.arm is None or args.seed is None: parser.error('run requires --arm and --seed')
        from .phase5 import run
        args.stage, args.steps, args.lr, args.coverage = 'flopmatch', allocation(args.arm)['steps'], .001, .5
        args.concurrent, args.resume_id = False, None
        raise SystemExit(run(args, flop_matched=True))


if __name__ == '__main__': main()

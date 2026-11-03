"""Nine fresh paired attempts, stopped at the unchanged confirmed quality target."""
from hashlib import sha256
import json
import math
import os
import time
from .budget import ROOT
from .engine import provenance
from .processes import configuration
from .study import Q_PATH, Q_HASH
from . import targetbudget

DIRECTORY = targetbudget.DIRECTORY
BUDGET = 17894645301248
ORDER = [(4, 'D8'), (4, 'D32'), (4, 'C32'), (5, 'D32'), (5, 'C32'), (5, 'D8'),
         (6, 'C32'), (6, 'D8'), (6, 'D32')]
HISTORY = {'research/phase4/ledger.json': '4df8c935088e45e99b02adad956aac0d07ab8627137d76f5e4d308cab14e6c40',
           'research/phase5/evidence_index.json': 'a4b3f14477c3557911f413a2da16b40adffa36ba894908a2ffd85e215c20f266',
           'research/phase5_flops/evidence_index.json': 'f4547e752cc8480e2bed036916b21a248a23c879da27c2c87bb0f8cec0920dd1'}
ANALYSIS = {'designation': 'prospective fresh-seed local replication on previously examined corpus/holdout',
            'primary': 'C32 versus the per-seed smaller cost of both D8 and D32, all three seeds',
            'target_rule': 'stop at first two consecutive declared monitor values <= original Q; charge second',
            'endpoint_selection': 'second crossing checkpoint; otherwise last saved boundary explicitly incomplete',
            'quality_margin': .02, 'individual_guard': .04, 'upper_coefficient': 1.885618084,
            'byte_median_maximum': .8, 'byte_individual_strict_maximum': 1.,
            'policies': ['common', 'favorable_full_baseline'],
            'stop_cost': 'report confirming-evaluation cost and complete checkpoint/inspection/STOP cost separately',
            'incomplete': 'nonattainment, execution failure, incomplete accounting or failed test cannot pass'}


def allocation(arm):
    from .phase5 import flops
    if arm not in ('D8', 'D32', 'C32'): raise ValueError('unallocated target-study arm')
    cfg = configuration('lm', arm, 4, .001, .5 if arm == 'C32' else 1.)
    cost, interval = int(flops(cfg)), cfg['H']
    rounds = 2*BUDGET // (interval*cost)
    return {'H': interval, 'steps': rounds*interval, 'rounds': rounds,
            'maximum_training_flops': 2*BUDGET,
            'compute_schedule': {'budget': BUDGET, 'per_step': cost},
            'evaluation_steps': [interval*(k*BUDGET // (16*interval*cost)) for k in range(33)]}


def check_history():
    for path, digest in HISTORY.items():
        if sha256((ROOT/path).read_bytes()).hexdigest() != digest: raise ValueError('historical artifact changed: '+path)


def protocol():
    check_history()
    if sha256(Q_PATH.read_bytes()).hexdigest() != Q_HASH: raise ValueError('original quality target changed')
    return {'runtime_source': provenance(), 'schedule_flop_budget': BUDGET, 'maximum_training_flops': 2*BUDGET,
            'order': [list(pair) for pair in ORDER], 'allocations': {a: allocation(a) for a in ('D8', 'D32', 'C32')},
            'history_sha256': dict(HISTORY), 'quality_target_sha256': Q_HASH,
            'Q': json.loads(Q_PATH.read_text())['Q_nats_per_target_byte'],
            'data_hash': json.loads((ROOT/'.phase4/data/manifest.json').read_text())['hash'],
            'seen_test_manifest_sha256': sha256((ROOT/'.phase5/data/test_manifest.json').read_bytes()).hexdigest(),
            'proposal_sha256': sha256((DIRECTORY/'PROPOSAL.md').read_bytes()).hexdigest(),
            'analysis': dict(ANALYSIS), 'caps': dict(targetbudget.CAPS),
            'convention': 'unchanged phase5.flops structural training estimates; evaluation/test separate'}


def freeze():
    result = dict(protocol(), status='awaiting reviewer approval', created_unix=time.time())
    with (DIRECTORY/'freeze.json').open('x') as stream: stream.write(json.dumps(result, indent=2, sort_keys=True)+'\n')
    return result


def check_freeze():
    result = json.loads((DIRECTORY/'freeze.json').read_text())
    if result['status'] != 'approved': raise ValueError('target study needs reviewer source/configuration approval')
    expected = protocol()
    if any(result.get(key) != value for key, value in expected.items()): raise ValueError('frozen target-study protocol/source changed')
    return result


def reserve(config):
    check_freeze(); targetbudget.open_session(); targetbudget.check_time()
    arm = config['arm']; plan = allocation(arm)
    expected = dict(kind='lm', stage='targetquality', arm=arm, seed=config['seed'], lr=.001,
                    steps=plan['steps'], coverage=.5 if arm == 'C32' else 1., fixed=False, concurrent=False)
    if config != expected: raise ValueError('outside fixed target-study allocation')
    with targetbudget.ledger() as data:
        attempts = data['attempts']
        if targetbudget.active(data): raise ValueError('active/unreconciled attempt or test')
        if len(attempts) >= 9 or ORDER[len(attempts)] != (config['seed'], arm): raise ValueError('nine-attempt fixed order/cap')
        attempt_id = f"{len(attempts)+1:02d}-lm-targetquality-{arm}-s{config['seed']}"
        attempts.append(dict(config, id=attempt_id, phase=5, study='phase5_target', status='running',
                             pid=os.getpid(), started_unix=time.time()))
        return attempt_id


def first_crossing(rows, arm):
    grid = allocation(arm)['evaluation_steps']
    if any(r['split'] != 'monitor' for r in rows) or [r['step'] for r in rows] != grid[:len(rows)]:
        raise ValueError('monitor observations differ from declared target-study grid')
    q = json.loads(Q_PATH.read_text())['Q_nats_per_target_byte']
    for first, second in zip(rows, rows[1:]):
        if all(math.isfinite(r['loss']) and r['loss'] <= q for r in (first, second)): return second
    return None


def to_quality(report):
    hit = first_crossing(report['evaluations'], report['config']['arm'])
    if report['status'] != 'complete' or not report.get('accounting_complete') or report.get('target_status') != 'attained': return None
    if (hit is None or hit != report['evaluations'][-1] or report['steps_completed'] != hit['step']
            or report['last_checkpoint']['step'] != hit['step'] or report['last_checkpoint']['state_hash'] != hit['state_hash']):
        raise ValueError('reported successful stop differs from first confirmed-Q checkpoint')
    return hit


def check_test_selection(report):
    frozen = check_freeze(); digest = sha256((DIRECTORY/'freeze.json').read_bytes()).hexdigest()
    gate = json.loads((DIRECTORY/'test_gate.json').read_text())
    if gate['status'] != 'approved for once-only seen-holdout test' or gate['freeze_sha256'] != digest:
        raise ValueError('parent once-only stopping-checkpoint test gate required')
    cfg = report['config']; plan = allocation(cfg['arm'])
    if (report.get('test_status') or report['status'] not in ('complete', 'censored', 'failed', 'interrupted')
            or cfg['stage'] != 'targetquality' or report.get('freeze_sha256') != digest
            or report['manifest']['compute_schedule'] != plan['compute_schedule'] or 'last_checkpoint' not in report):
        raise ValueError('not an untested selected target-study checkpoint')
    hit = to_quality(report)
    cp = report['last_checkpoint']
    if cp['step'] not in plan['evaluation_steps'] or cp['step'] == 0: raise ValueError('not a saved monitor boundary')
    observations = [r for r in report['evaluations'] if r['step'] == cp['step']]
    if (cp['step'] > report['steps_completed'] or len(observations) != 1
            or observations[0]['state_hash'] != cp['state_hash']): raise ValueError('checkpoint differs from its recorded monitor state')
    expected = {'id': report['id'], 'step': cp['step'], 'checkpoint': cp['path'], 'state_hash': cp['state_hash'],
                'target_attained': hit is not None}
    if [r for r in gate['selected_endpoints'] if r['id'] == report['id']] != [expected]: raise ValueError('checkpoint differs from parent selection')
    return frozen


def main():
    import argparse
    import torch
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['init', 'freeze', 'run', 'test', 'analyze', 'close', 'reconcile'])
    parser.add_argument('--arm', choices=['D8', 'D32', 'C32']); parser.add_argument('--seed', type=int, choices=[4, 5, 6]); parser.add_argument('--id')
    args = parser.parse_args()
    if args.action == 'run':
        if args.arm is None or args.seed is None: parser.error('run requires --arm and --seed')
        from .phase5 import run
        args.stage, args.steps, args.lr = 'targetquality', allocation(args.arm)['steps'], .001
        args.coverage, args.concurrent, args.resume_id = .5 if args.arm == 'C32' else 1., False, None
        raise SystemExit(run(args, target_quality=True))
    torch.set_num_threads(2); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    if args.action == 'init': check_history(); result = targetbudget.initialize()
    elif args.action == 'freeze': result = freeze()
    elif args.action == 'close': result = {'charged_active_seconds': targetbudget.close_session()}
    elif args.action == 'reconcile':
        if args.id is None: parser.error('reconcile requires --id')
        result = targetbudget.reconcile(args.id)
    elif args.action == 'test':
        if args.id is None: parser.error('test requires --id')
        from .final_test import evaluate
        targetbudget.open_session(); result = evaluate(args.id, target_quality=True)
    else:
        from .target_analysis import analyze
        result = analyze()
    print(json.dumps(result), flush=True)


if __name__ == '__main__': main()

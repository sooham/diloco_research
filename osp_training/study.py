"""Frozen Phase 5 allocations and analysis; no outcome-dependent tuning."""
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import statistics
import time
from .budget import ROOT, ledger, study_seconds
from .engine import canonical, provenance
from .summarize import last_two

DIRECTORY = ROOT / 'research/phase5'
Q_PATH = ROOT / 'research/phase4/quality_target.json'
Q_HASH = '436359ace8ad423c79e7c0647aa58c3a30ed5ce1be1e804f5eefc3c45c8b43cd'


def reports():
    return [json.loads(path.read_text()) for path in sorted((DIRECTORY / 'results').glob('*.json'))]


def reserve(config):
    stage, arm, steps, seed, coverage = (config[k] for k in ('stage', 'arm', 'steps', 'seed', 'coverage'))
    if config['kind'] != 'lm' or config['fixed'] or config['lr'] not in (.0003, .001): raise ValueError('outside LM contract')
    allocated = {
        'resource': steps == 32 and arm == 'C32' and seed == 0 and coverage == .5,
        'tuning': steps == 256 and arm == 'C8' and seed == 0 and coverage == .5,
        'confirmation': steps == 2048 and seed in (1, 2, 3) and ((arm in ('O', 'C8', 'C32') and coverage == .5) or (arm in ('D8', 'D32') and coverage == 1) or (arm == 'R' and seed == 1 and coverage == 1)),
        'ablation': steps == 2048 and arm in ('C1', 'A32') and seed == 1 and coverage == .5,
        'diagnosis': steps == 2048 and arm in ('O', 'C8', 'C32') and seed == 0 and coverage == .75,
        'probe': steps == 128 and seed == 1 and ((arm == 'D32' and coverage == 1) or (arm == 'C32' and coverage == .5)),
    }
    if not allocated.get(stage) or config['concurrent'] != (stage == 'probe'): raise ValueError('outside frozen allocation')
    target = json.loads(Q_PATH.read_text())
    if target['Q_nats_per_target_byte'] != 2.051837249174714 or sha256(Q_PATH.read_bytes()).hexdigest() != Q_HASH: raise ValueError('frozen target artifact changed')
    gate = json.loads((DIRECTORY / 'implementation_gate.json').read_text())
    if gate.get('status') != 'approved' or gate.get('runtime_source') != provenance(): raise ValueError('source needs implementation review gate')
    if stage not in ('resource', 'tuning'):
        frozen = json.loads((DIRECTORY / 'freeze.json').read_text())
        if frozen['runtime_source'] != provenance(): raise ValueError('source changed after confirmation freeze')
        if frozen['data_hash'] != json.loads((ROOT / '.phase4/data/manifest.json').read_bytes())['hash']: raise ValueError('data changed after freeze')
        family = 'C' if arm.startswith(('C', 'A')) else ('D' if arm.startswith('D') else arm)
        if config['lr'] != frozen['learning_rates'][family]: raise ValueError('not the frozen learning rate')
    if stage == 'diagnosis' and not diagnosis_allowed(): raise ValueError('overlap diagnosis trigger absent')
    with ledger() as data:
        if data['active_session_started'] is None: data['active_session_started'] = time.time()
        if any(a['status'] == 'running' for a in data['attempts']): raise ValueError('another attempt needs reconciliation')
        if len([a for a in data['attempts'] if a['kind'] == 'lm']) >= 40 or study_seconds(data) >= 86400: raise ValueError('study cap reached')
        if stage == 'resource' and config['lr'] != .001: raise ValueError('resource uses the fixed pilot rate')
        fields = ('stage', 'arm', 'seed', 'coverage') + (('lr',) if stage == 'tuning' else ())
        if any(a.get('phase') == 5 and a['status'] == 'complete' and all(a.get(k) == config[k] for k in fields) for a in data['attempts']): raise ValueError('allocated setting already complete')
        attempt_id = f"{len(data['attempts'])+1:02d}-lm-{stage}-{arm}-s{seed}"
        data['attempts'].append(dict(config, phase=5, id=attempt_id, status='running', pid=os.getpid(), started_unix=time.time()))
        return attempt_id


def to_quality(run):
    rows = [e for e in run['evaluations'] if e['split'] == 'monitor']
    q = json.loads(Q_PATH.read_text())['Q_nats_per_target_byte']
    for previous, current in zip(rows, rows[1:]):
        if current['step']-previous['step'] == 128 and previous['loss'] <= q and current['loss'] <= q:
            return current
    return None


def diagnosis_allowed():
    rows = reports()
    def arm_rows(arm): return [r for r in rows if r['config']['stage'] == 'confirmation' and r['config']['arm'] == arm]
    osp = arm_rows('O')
    combined = arm_rows('C8') + arm_rows('C32')
    return (len(osp) == 3 and len(combined) == 6 and all(r['status'] == 'complete' for r in osp+combined)
            and all(math.isfinite(e['loss']) for r in osp for e in r['evaluations'])
            and all(r['evaluations'][0]['loss'] - r['evaluations'][-1]['loss'] >= .1 for r in osp)
            and all(not all(to_quality(r) for r in arm_rows(arm)) for arm in ('C8', 'C32')))


def freeze():
    trials = [r for r in reports() if r['config']['stage'] == 'tuning' and r['status'] == 'complete']
    if len(trials) != 2 or sorted(r['config']['lr'] for r in trials) != [.0003, .001]: raise ValueError('two C tuning trials required')
    if len({canonical(r['runtime_source']) for r in trials}) != 1 or trials[0]['runtime_source'] != provenance(): raise ValueError('tuning source changed')
    if len({r['data_manifest']['hash'] for r in trials}) != 1: raise ValueError('tuning data changed')
    selected = min(trials, key=lambda r: (last_two(r, 'tune', (128, 256)), r['config']['lr']))
    baseline = json.loads((ROOT / 'research/phase4/selection.json').read_text())
    from .phase5 import flops
    from .processes import configuration
    result = {'status': 'frozen before confirmation and official test', 'unix': time.time(),
              'runtime_source': provenance(), 'data_hash': trials[0]['data_manifest']['hash'],
              'quality_target_sha256': sha256(Q_PATH.read_bytes()).hexdigest(),
              'contract_sha256': sha256((ROOT / 'research/phase2/EXPERIMENTS.md').read_bytes()).hexdigest(),
              'learning_rates': {'R': baseline['decisions']['R']['lr'], 'O': baseline['decisions']['O']['lr'],
                                 'D': baseline['decisions']['D8']['lr'], 'C': selected['config']['lr']},
              'C_trials': [{'id': r['id'], 'lr': r['config']['lr'], 'last_two_tune_mean': last_two(r, 'tune', (128, 256))} for r in trials],
              'analysis_rules': json.loads(Q_PATH.read_text())['analysis_rules'],
              'primary': 'C32 versus both D8 and D32; C8 secondary',
              'test_checkpoint_selection': '2048-step endpoint for every confirmation/ablation/diagnosis row; last complete boundary only if resource-censored and explicitly incomplete',
              'confirmation_order': [['O', 'D8', 'D32', 'C8', 'C32', 'R'], ['D32', 'C8', 'C32', 'O', 'D8'], ['C32', 'O', 'D8', 'D32', 'C8']],
              'timeout_seconds': 120, 'memory_claim': 'Native allocator selected-phase diagnostics only; incomplete temporal coverage cannot establish joint memory screen.'}
    result['compute_matched_training_flops'] = flops(configuration('lm', 'C32', 1, selected['config']['lr']))*2048
    result['compute_convention'] = 'phase5.flops: multiply-add=2; backward2x matrix forward; Adam16ops/parameter; family-specific aggregation; excludes documented nonmatrix terms'
    path = DIRECTORY / 'freeze.json'
    if path.exists(): raise ValueError('freeze is immutable')
    path.write_text(json.dumps(result, indent=2, sort_keys=True)+'\n')
    return result


def paired_quality(rows, arm, comparator):
    rows = [r for r in rows if r['config']['stage'] == 'confirmation']
    pairs = []
    for seed in (1, 2, 3):
        a = [r for r in rows if r['config']['arm'] == arm and r['config']['seed'] == seed]
        b = [r for r in rows if r['config']['arm'] == comparator and r['config']['seed'] == seed]
        if len(a) != 1 or len(b) != 1 or any(r['status'] != 'complete' or r['steps_completed'] != 2048
                or r.get('test_status') != 'complete' or not r.get('test', {}).get('complete_endpoint')
                or not math.isfinite(r['test']['loss']) for r in a+b): return {'status': 'incomplete'}
        pairs.append(a[0]['test']['loss']-b[0]['test']['loss'])
    mean, sd = statistics.mean(pairs), statistics.stdev(pairs)
    upper = mean + 1.885618084 * sd / math.sqrt(3)
    return {'status': 'complete', 'differences': pairs, 'mean': mean, 'sample_sd': sd, 'range': [min(pairs), max(pairs)],
            'upper_one_sided_90': upper, 'passes': upper <= .02 and max(pairs) <= .04}

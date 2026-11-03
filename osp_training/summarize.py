"""Freeze the predeclared baseline learning rates and quality target."""
from hashlib import sha256
import argparse
import json
import math
from pathlib import Path
from .budget import ROOT
from .engine import canonical


def completed(stage):
    rows = [json.loads(p.read_text()) for p in (ROOT / 'research/phase4/results').glob('*.json')]
    return [r for r in rows if r['config']['kind'] == 'lm' and r['config']['stage'] == stage and r['status'] == 'complete']


def last_two(run, split, steps):
    found = [e for e in run['evaluations'] if e['split'] == split and e['step'] in steps]
    if sorted(e['step'] for e in found) != list(steps) or any(not math.isfinite(e['loss']) for e in found):
        raise ValueError('missing, repeated, or invalid scheduled evaluations')
    return sum(e['loss'] for e in found) / 2


def select():
    rows = completed('tuning')
    if len(rows) != 6 or len({r['data_manifest']['hash'] for r in rows}) != 1 or len({canonical(r['runtime_source']) for r in rows}) != 1:
        raise ValueError('all six tuning trials must share one dataset/runtime/source')
    decisions = {}
    for arm in ('R', 'O', 'D8'):
        family = [r for r in rows if r['config']['arm'] == arm]
        if len(family) != 2 or sorted(r['config']['lr'] for r in family) != [.0003, .001]:
            raise ValueError('both predeclared trials must complete for ' + arm)
        scores = [{'id': r['id'], 'lr': r['config']['lr'], 'score': last_two(r, 'tune', (128, 256)),
                   'source': r['runtime_source'], 'data_hash': r['data_manifest']['hash']} for r in family]
        decisions[arm] = {'lr': min(scores, key=lambda x: (x['score'], x['lr']))['lr'], 'trials': scores}
    result = {'criterion': 'mean tune loss at128/256, ties choose lower lr; D32 inheritsD8', 'decisions': decisions}
    path = ROOT / 'research/phase4/selection.json'
    path.write_text(json.dumps(result, indent=2, sort_keys=True)+'\n')
    return result


def freeze():
    rows = completed('target')
    if sorted(r['config']['arm'] for r in rows) != ['D32', 'D8'] or any(r['steps_completed'] != 2048 for r in rows):
        raise ValueError('both full2048step target baselines must complete')
    if len({r['data_manifest']['hash'] for r in rows}) != 1 or len({canonical(r['runtime_source']) for r in rows}) != 1:
        raise ValueError('target sources/data differ')
    selection = json.loads((ROOT / 'research/phase4/selection.json').read_text())
    selected_trials = selection['decisions']['D8']['trials']
    if any(t['source'] != rows[0]['runtime_source'] or t['data_hash'] != rows[0]['data_manifest']['hash'] for t in selected_trials):
        raise ValueError('target source/data differ from D tuning')
    if any(r['config']['lr'] != selection['decisions']['D8']['lr'] for r in rows): raise ValueError('target does not use selected D rate')
    scores = {r['config']['arm']: last_two(r, 'monitor', (1920, 2048)) for r in rows}
    winner = min(rows, key=lambda r: scores[r['config']['arm']])
    initial = next(e['loss'] for e in winner['evaluations'] if e['split'] == 'monitor' and e['step'] == 0)
    reference = min(scores.values())
    if initial - reference < .1: raise ValueError('useful baseline gate failed')
    result = {'status': 'frozen before any combined training or test metrics', 'L_ref': reference, 'epsilon': .02,
              'Q_nats_per_target_byte': reference + .02, 'baseline_scores': scores, 'initial_monitor': initial,
              'baseline_ids': [r['id'] for r in rows], 'baseline_configs': [r['config'] for r in rows],
              'runtime_source': rows[0]['runtime_source'], 'data_manifest': rows[0]['data_manifest'],
              'baseline_monitor_metrics': {r['id']: r['evaluations'] for r in rows},
              'analysis_file_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
              'experiment_contract_sha256': sha256((ROOT / 'research/phase2/EXPERIMENTS.md').read_bytes()).hexdigest(),
              'analysis_rules': {'reach_Q': 'two consecutive scheduled monitor evaluations<=Q, charge through second',
                                 'monitor_cadence_steps': 128, 'final_checkpoint': 'step2048, or explicitly incomplete lastcommitted ifcensored',
                                 'test': 'unread inPhase4; once per final selected checkpoint inPhase5',
                                 'confirmation_seeds': [1, 2, 3], 'primary': 'C32 against bothD8/D32',
                                 'quality_margin': .02, 'per_seed_guard': .04, 'paired_t_90_one_sided': 1.885618084,
                                 'median_communication_ratio_max': .8, 'all_ratios_below': 1.0}}
    path = ROOT / 'research/phase4/quality_target.json'
    if path.exists() and json.loads(path.read_text()) != result: raise ValueError('frozen target already exists and differs')
    path.write_text(json.dumps(result, indent=2, sort_keys=True)+'\n')
    return {'Q': result['Q_nats_per_target_byte'], 'scores': scores}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('action', choices=['select', 'freeze'])
    args = parser.parse_args()
    print(json.dumps(select() if args.action == 'select' else freeze(), indent=2))

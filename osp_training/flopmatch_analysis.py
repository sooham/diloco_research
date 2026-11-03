"""Exploratory analysis, keeping original Phase 5 reports and decisions intact."""
from hashlib import sha256
import json
import math
import statistics
from .budget import ROOT
from .flopmatch import DIRECTORY, ANALYSIS, allocation, check_freeze, to_quality
from .study import to_quality as original_to_quality


def quality(rows, arm, comparator, metric='test'):
    pairs = []
    for seed in (1, 2, 3):
        pair = [next((r for r in rows if r['config']['arm'] == a and r['config']['seed'] == seed), None)
                for a in (arm, comparator)]
        if any(r is None or r['status'] != 'complete' or r['steps_completed'] !=
               (allocation(r['config']['arm'])['steps'] if r.get('addendum') == 'flop_matched' else 2048) for r in pair):
            return {'status': 'incomplete', 'differences': pairs}
        if metric == 'test':
            if any(r.get('test_status') != 'complete' or not r.get('test', {}).get('complete_endpoint')
                   or not math.isfinite(r['test']['loss']) for r in pair): return {'status': 'incomplete', 'differences': pairs}
            loss = lambda r: r['test']['loss']
        else:
            loss = lambda r: r['evaluations'][-1]['loss']
            if any(not math.isfinite(loss(r)) for r in pair): return {'status': 'incomplete', 'differences': pairs}
        pairs.append(loss(pair[0])-loss(pair[1]))
    mean, sd = statistics.mean(pairs), statistics.stdev(pairs)
    upper = mean+ANALYSIS['upper_coefficient']*sd/math.sqrt(3)
    return {'status': 'complete', 'differences': pairs, 'mean': mean, 'sample_sd': sd,
            'range': [min(pairs), max(pairs)], 'upper_one_sided_90': upper,
            'passes': upper <= ANALYSIS['quality_margin'] and max(pairs) <= ANALYSIS['individual_guard'],
            'interpretation': 'exploratory descriptive screen; holdout and seeds already seen'}


def target(row):
    return to_quality(row) if row.get('addendum') == 'flop_matched' else original_to_quality(row)


def byte_screen(rows, arm, comparators=('D8', 'D32'), favorable=False):
    pairs, ratios = [], []
    for seed in (1, 2, 3):
        selected = {a: next((r for r in rows if r['config']['arm'] == a and r['config']['seed'] == seed), None)
                    for a in (arm, *comparators)}
        missing = [a for a, r in selected.items() if r is None or r['status'] != 'complete'
                   or not r.get('accounting_complete') or target(r) is None]
        if missing:
            pairs.append({'seed': seed, 'status': 'incomplete', 'missing_or_nonattaining': missing}); continue
        reached = {a: target(r) for a, r in selected.items()}
        def cost(a):
            key = 'favorable_full_baseline_bytes' if favorable and a.startswith('D') else 'application_bytes'
            return reached[a]['communication'][key]
        best = min(comparators, key=cost); ratio = cost(arm)/cost(best); ratios.append(ratio)
        pairs.append({'seed': seed, 'status': 'complete', 'comparator': best, 'C_bytes': cost(arm),
                      'baseline_bytes': cost(best), 'ratio': ratio})
    result = {'status': 'complete' if len(ratios) == 3 else 'incomplete', 'pairs': pairs}
    if len(ratios) == 3:
        result.update(median=statistics.median(ratios), range=[min(ratios), max(ratios)],
                      passes=statistics.median(ratios) <= .8 and max(ratios) < 1)
    return result


def analyze():
    frozen = check_freeze(); digest = sha256((DIRECTORY/'freeze.json').read_bytes()).hexdigest()
    baseline = [json.loads((ROOT/r['path']).read_text()) for r in frozen['baseline_files']]
    combined = [json.loads(p.read_text()) for p in sorted((DIRECTORY/'results').glob('*.json'))]
    if len({(r['config']['arm'], r['config']['seed']) for r in combined}) != len(combined): raise ValueError('duplicate exploratory arm/seed')
    for row in combined:
        if row['runtime_source'] != frozen['runtime_source'] or row['freeze_sha256'] != digest: raise ValueError('report differs from frozen source')
    rows = baseline+combined; costs = []
    for row in rows:
        cfg = row['config']; hit = target(row)
        costs.append({'id': row['id'], 'arm': cfg['arm'], 'seed': cfg['seed'], 'status': row['status'],
                      'source': 'new exploratory C' if row.get('addendum') == 'flop_matched' else 'retained original D',
                      'steps_completed': row['steps_completed'], 'consumed_steps': row['consumed_steps'],
                      'training_flops': row.get('estimated_training_flops'),
                      'evaluation_flops': row.get('estimated_evaluation_flops'),
                      'test_flops': row.get('test', {}).get('estimated_forward_flops'),
                      'training_targets': row.get('training_target_exposures'),
                      'training_attempt_elapsed_seconds': row.get('training_attempt_elapsed_seconds', row['elapsed_seconds']),
                      'end_to_end_including_final_test_seconds': row.get('end_to_end_including_final_test_seconds'),
                      'endpoint_monitor_loss': row['evaluations'][-1]['loss'] if row['evaluations'] else None,
                      'test_status': row.get('test_status'), 'test_loss': row.get('test', {}).get('loss'),
                      'to_Q': hit, 'final_communication_including_checkpoint_stop': row.get('communication'),
                      'accounting_complete': row.get('accounting_complete', False),
                      'max_sampled_aggregate_rss_bytes': row.get('max_sampled_aggregate_rss_upper_bound')})
    result = {'designation': ANALYSIS['designation'], 'training_flop_budget': frozen['training_flop_budget'],
              'freeze_sha256': digest, 'costs': costs, 'comparisons': {}}
    for arm in ('C32', 'C8'):
        result['comparisons'][arm] = {
            'test_quality': {d: quality(rows, arm, d) for d in ('D8', 'D32')},
            'endpoint_monitor_quality': {d: quality(rows, arm, d, 'monitor') for d in ('D8', 'D32')},
            'best_D_bytes': {p: byte_screen(rows, arm, favorable=p == 'favorable') for p in ('common', 'favorable')},
            'individual_D_bytes': {d: {p: byte_screen(rows, arm, (d,), p == 'favorable') for p in ('common', 'favorable')} for d in ('D8', 'D32')}}
    (DIRECTORY/'analysis.json').write_text(json.dumps(result, indent=2, sort_keys=True)+'\n')
    return result

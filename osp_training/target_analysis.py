"""Prespecified target-cost and stopping-model quality analysis for seeds 4–6."""
from hashlib import sha256
import json
import math
import statistics
from .targetstudy import DIRECTORY, ORDER, ANALYSIS, check_freeze, to_quality


def select(rows, arm, seed):
    return next((r for r in rows if r['config']['arm'] == arm and r['config']['seed'] == seed), None)


def quality(rows, comparator):
    pairs, differences = [], []
    for seed in (4, 5, 6):
        selected = {a: select(rows, a, seed) for a in ('C32', comparator)}
        missing = [a for a, r in selected.items() if r is None or to_quality(r) is None
                   or r.get('test_status') != 'complete' or not r.get('test', {}).get('complete_endpoint')
                   or not math.isfinite(r['test']['loss'])]
        if missing:
            pairs.append({'seed': seed, 'status': 'incomplete', 'missing_or_ineligible': missing}); continue
        difference = selected['C32']['test']['loss']-selected[comparator]['test']['loss']
        differences.append(difference); pairs.append({'seed': seed, 'status': 'complete', 'difference': difference})
    result = {'status': 'complete' if len(differences) == 3 else 'incomplete', 'pairs': pairs}
    if len(differences) == 3:
        mean, sd = statistics.mean(differences), statistics.stdev(differences)
        upper = mean+ANALYSIS['upper_coefficient']*sd/math.sqrt(3)
        result.update(mean=mean, sample_sd=sd, upper_one_sided_90=upper,
                      range=[min(differences), max(differences)],
                      passes=upper <= ANALYSIS['quality_margin'] and max(differences) <= ANALYSIS['individual_guard'])
    return result


def byte_comparison(rows, comparators=('D8', 'D32'), favorable=False, completed_stop=False):
    pairs, ratios = [], []
    for seed in (4, 5, 6):
        selected = {a: select(rows, a, seed) for a in ('C32', *comparators)}
        missing = [a for a, r in selected.items() if r is None or to_quality(r) is None]
        if missing:
            pairs.append({'seed': seed, 'status': 'incomplete', 'missing_or_nonattaining': missing}); continue
        def cost(arm):
            row = selected[arm]
            traffic = row['communication'] if completed_stop else to_quality(row)['communication']
            key = 'favorable_full_baseline_bytes' if favorable and arm.startswith('D') else 'application_bytes'
            return traffic[key]
        best = min(comparators, key=cost); ratio = cost('C32')/cost(best); ratios.append(ratio)
        pairs.append({'seed': seed, 'status': 'complete', 'comparator': best, 'C_bytes': cost('C32'),
                      'baseline_bytes': cost(best), 'ratio': ratio})
    result = {'status': 'complete' if len(ratios) == 3 else 'incomplete', 'pairs': pairs,
              'cost_boundary': 'completed checkpoint/inspection/STOP' if completed_stop else 'confirming evaluation'}
    if len(ratios) == 3:
        result.update(median=statistics.median(ratios), range=[min(ratios), max(ratios)])
        if not completed_stop:
            result['passes'] = result['median'] <= ANALYSIS['byte_median_maximum'] and max(ratios) < ANALYSIS['byte_individual_strict_maximum']
    return result


def analyze():
    frozen = check_freeze(); digest = sha256((DIRECTORY/'freeze.json').read_bytes()).hexdigest()
    rows = [json.loads(path.read_text()) for path in sorted((DIRECTORY/'results').glob('*.json'))]
    keys = [(r['config']['seed'], r['config']['arm']) for r in rows]
    if len(set(keys)) != len(keys) or any(key not in ORDER for key in keys): raise ValueError('unallocated/duplicate target-study result')
    costs = []
    for row in rows:
        if row.get('unobserved_hard_interruption'):
            from . import targetbudget
            with targetbudget.ledger() as ledger:
                allocated = [a for a in ledger['attempts'] if a['id'] == row['id']]
            if (len(allocated) != 1 or allocated[0]['status'] != 'failed' or row['status'] != 'failed'
                    or row.get('accounting_complete') or row['evaluations'] or 'last_checkpoint' in row
                    or (allocated[0]['seed'], allocated[0]['arm']) != (row['config']['seed'], row['config']['arm'])):
                raise ValueError('unobserved interruption cannot contain successful/measured evidence')
        elif row['runtime_source'] != frozen['runtime_source'] or row['freeze_sha256'] != digest:
            raise ValueError('result source/freeze differs')
        hit = to_quality(row); traffic = row.get('communication', {}); test = row.get('test', {})
        costs.append({'id': row['id'], 'arm': row['config']['arm'], 'seed': row['config']['seed'],
                      'status': row['status'], 'target_status': row['target_status'], 'reason': row['reason'],
                      'provenance_limitation': row.get('provenance_limitation'),
                      'steps_completed': row['steps_completed'], 'consumed_steps': row['consumed_steps'],
                      'rounds_completed': row.get('rounds_completed'), 'training_flops': row.get('estimated_training_flops'),
                      'evaluation_flops': row.get('estimated_evaluation_flops'), 'test_flops': test.get('estimated_forward_flops'),
                      'training_targets': row.get('training_target_exposures'), 'unique_training_segments': row.get('unique_training_segments'),
                      'completed_stop_elapsed_seconds': row.get('completed_stop_elapsed_seconds'),
                      'end_to_end_including_final_test_seconds': row.get('end_to_end_including_final_test_seconds'),
                      'to_Q': hit, 'last_monitor': row['evaluations'][-1] if row['evaluations'] else None,
                      'complete_stop_communication': traffic, 'test_status': row.get('test_status'),
                      'test_loss': test.get('loss'), 'test_communication': test.get('communication'),
                      'all_in_application_bytes': traffic['application_bytes']+test.get('communication', {}).get('application_bytes', 0) if 'application_bytes' in traffic else None,
                      'all_in_accounting_complete': row.get('accounting_complete', False) and row.get('test_status') == 'complete',
                      'accounting_complete': row.get('accounting_complete', False),
                      'max_sampled_aggregate_rss_bytes': row.get('max_sampled_aggregate_rss_upper_bound')})
    comparisons = {'test_quality': {d: quality(rows, d) for d in ('D8', 'D32')},
                   'best_D_bytes': {p: byte_comparison(rows, favorable=p == 'favorable') for p in ('common', 'favorable')},
                   'individual_D_bytes': {d: {p: byte_comparison(rows, (d,), p == 'favorable') for p in ('common', 'favorable')} for d in ('D8', 'D32')},
                   'completed_stop_best_D_bytes': {p: byte_comparison(rows, favorable=p == 'favorable', completed_stop=True) for p in ('common', 'favorable')}}
    required = list(comparisons['test_quality'].values())+list(comparisons['best_D_bytes'].values())
    decision = 'failed' if any(r.get('passes') is False for r in required) else ('passed' if all(r.get('passes') is True for r in required) else 'incomplete')
    result = {'designation': ANALYSIS['designation'], 'freeze_sha256': digest, 'schedule_flop_budget': frozen['schedule_flop_budget'],
              'maximum_training_flops': frozen['maximum_training_flops'], 'primary_screen': decision,
              'costs': costs, 'comparisons': comparisons}
    (DIRECTORY/'analysis.json').write_text(json.dumps(result, indent=2, sort_keys=True)+'\n')
    return result

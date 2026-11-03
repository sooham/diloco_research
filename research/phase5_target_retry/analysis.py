"""Separate recovery-amended comparison; original study remains incomplete."""
import json
from pathlib import Path
from osp_training.target_analysis import quality, byte_comparison
from osp_training.targetstudy import to_quality
from retry import HERE, ORIGINAL, FAILED_ID, ATTEMPT_ID, check_freeze, digest


def analyze():
    frozen = check_freeze()
    original = [json.loads(p.read_text()) for p in sorted((ORIGINAL/'results').glob('*.json'))]
    failed = next(r for r in original if r['id'] == FAILED_ID)
    path = HERE/'results'/f'{ATTEMPT_ID}.json'
    retry = json.loads(path.read_text()) if path.exists() else None
    rows = [r for r in original if r['id'] != FAILED_ID]
    if retry:
        if retry.get('unobserved_hard_interruption'):
            from osp_training import targetbudget
            with targetbudget.ledger() as ledger:
                allocated = [r for r in ledger['attempts'] if r['id'] == ATTEMPT_ID]
            if (len(allocated) != 1 or allocated[0]['status'] != 'failed' or retry['status'] != 'failed'
                    or retry.get('accounting_complete') or retry['evaluations'] or 'last_checkpoint' in retry
                    or retry['config'] != frozen['config']):
                raise ValueError('unobserved retry interruption cannot claim measured evidence')
        elif retry['runtime_source'] != frozen['runtime_source'] or retry['freeze_sha256'] != digest(HERE/'freeze.json'):
            raise ValueError('retry source/freeze differs')
        rows.append(retry)
    compared = []
    for step in (0, 160, 352):
        old = next(r for r in failed['evaluations'] if r['step'] == step)
        new = next((r for r in retry['evaluations'] if r['step'] == step), None) if retry else None
        compared.append({'step': step, 'available': new is not None,
                         'equal_loss': new['loss'] == old['loss'] if new else None,
                         'equal_state_hash': new['state_hash'] == old['state_hash'] if new else None})
    deterministic = all(r['available'] and r['equal_loss'] and r['equal_state_hash'] for r in compared)
    comparisons = {'test_quality': {d: quality(rows, d) for d in ('D8', 'D32')},
                   'best_D_bytes': {p: byte_comparison(rows, favorable=p == 'favorable') for p in ('common', 'favorable')},
                   'individual_D_bytes': {d: {p: byte_comparison(rows, (d,), p == 'favorable') for p in ('common', 'favorable')} for d in ('D8', 'D32')},
                   'completed_stop_best_D_bytes': {p: byte_comparison(rows, favorable=p == 'favorable', completed_stop=True) for p in ('common', 'favorable')}}
    required = list(comparisons['test_quality'].values())+list(comparisons['best_D_bytes'].values())
    decision = 'failed' if any(r.get('passes') is False for r in required) else ('passed' if all(r.get('passes') is True for r in required) else 'incomplete')
    if not deterministic: decision = 'incomplete' if any(not r['available'] for r in compared) else 'failed validation'
    hit = to_quality(retry) if retry else None
    previous_bytes = failed['communication']['application_bytes']
    previous_test_bytes = failed['test']['communication']['application_bytes']
    recovery = {'original_failed_id': FAILED_ID, 'training_steps': failed['consumed_steps'],
                'training_flops': failed['estimated_training_flops'],
                'completed_monitor_flops_lower_bound': failed['estimated_evaluation_flops'],
                'training_attempt_seconds': failed['training_attempt_elapsed_seconds'],
                'diagnostic_test_reload_seconds': failed['elapsed_seconds']-failed['training_attempt_elapsed_seconds'],
                'application_bytes_lower_bound': previous_bytes, 'diagnostic_test_bytes': previous_test_bytes,
                'exact_failure_inclusive_traffic_available': False, 'exact_failure_inclusive_byte_screen': 'unavailable',
                'limitation': 'Partial evaluation and post-inspection failure traffic are unknown; sums and ratios below are lower bounds, not exact savings.'}
    if hit:
        recovery.update(training_to_Q_seconds=failed['training_attempt_elapsed_seconds']+hit['elapsed_seconds'],
                        training_to_Q_application_bytes_lower_bound=previous_bytes+hit['communication']['application_bytes'],
                        completed_stop_application_bytes_lower_bound=previous_bytes+retry['communication']['application_bytes'],
                        training_steps_to_Q=failed['consumed_steps']+retry['consumed_steps'],
                        training_flops_to_Q=failed['estimated_training_flops']+retry['estimated_training_flops'])
        recovery['to_Q_ratio_lower_bounds'] = {}
        for policy in ('common', 'favorable'):
            costs = {r['config']['arm']: to_quality(r)['communication']['favorable_full_baseline_bytes' if policy == 'favorable' else 'application_bytes']
                     for r in original if r['config']['seed'] == 5 and r['config']['arm'] in ('D8', 'D32')}
            recovery['to_Q_ratio_lower_bounds'][policy] = {arm: recovery['training_to_Q_application_bytes_lower_bound']/cost for arm, cost in costs.items()}
        if retry.get('test_status') == 'complete':
            recovery['all_in_application_bytes_lower_bound'] = previous_bytes+previous_test_bytes+retry['communication']['application_bytes']+retry['test']['communication']['application_bytes']
            recovery['all_in_attempt_seconds'] = failed['elapsed_seconds']+retry['elapsed_seconds']
    result = {'designation': frozen['analysis']['designation'], 'original_primary_screen': 'incomplete',
              'clean_retry_amended_screen': decision, 'retry_id': ATTEMPT_ID, 'freeze_sha256': digest(HERE/'freeze.json'),
              'deterministic_prefix': {'passes': deterministic, 'observations': compared}, 'comparisons': comparisons,
              'failed_work_recovery_overhead': recovery,
              'retry_to_Q': hit, 'retry_status': retry['status'] if retry else 'not run',
              'retry_target_status': retry['target_status'] if retry else 'incomplete',
              'retry_test': retry.get('test') if retry else None}
    (HERE/'analysis.json').write_text(json.dumps(result, indent=2, sort_keys=True)+'\n')
    return result

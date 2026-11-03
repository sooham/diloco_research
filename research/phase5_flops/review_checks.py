"""Independent stdlib arithmetic/provenance checks; no training imports."""
from hashlib import sha256
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
BUDGET = 17894645301248
Q = 2.051837249174714


def read(path):
    return json.loads(path.read_text())


def crossing(row):
    observations = row['evaluations']
    for previous, current in zip(observations, observations[1:]):
        if max(previous['loss'], current['loss']) <= Q:
            return current
    return None


def check():
    frozen = read(HERE/'freeze.json')
    digest = sha256((HERE/'freeze.json').read_bytes()).hexdigest()
    assert frozen['training_flop_budget'] == BUDGET and frozen['status'] == 'approved'
    for name, expected in frozen['runtime_source']['sources'].items():
        assert sha256((ROOT/name).read_bytes()).hexdigest() == expected
    rows = [read(ROOT/b['path']) for b in frozen['baseline_files']]
    for b in frozen['baseline_files']:
        assert sha256((ROOT/b['path']).read_bytes()).hexdigest() == b['sha256']
    completed = []
    for path in sorted((HERE/'results').glob('*.json')):
        r = read(path); rows.append(r)
        assert r['freeze_sha256'] == digest and r['runtime_source'] == frozen['runtime_source']
        if r['status'] != 'complete':
            continue
        m = r['manifest']; h = m['H']; sizes = {n: math.prod(s) for n, s in m['shapes'].items()}
        assert r['accounting_complete'] and r['data_manifest']['hash'] == frozen['data_hash']
        forward = 4*(4*(8*2*128*128**2 + 4*2*128*128*512 + 4*2*128**2*128)+2*2*128*128*256)
        cost = 3*forward + 16*sum(m['P_i']) + sum(sizes[n]*(8*len(hs)+1)/h for n, hs in m['holders'].items())
        steps = h*int(BUDGET//(h*cost)); grid = [h*int(k*BUDGET//(16*h*cost)) for k in range(17)]
        assert cost == r['estimated_flops_per_training_step']
        assert r['steps_completed'] == r['consumed_steps'] == r['config']['steps'] == steps
        assert steps*cost <= BUDGET < (steps+h)*cost
        assert m['compute_schedule'] == {'budget': BUDGET, 'per_step': int(cost)}
        assert [e['step'] for e in r['evaluations']] == grid
        payload = 8*sum(sizes[n]*(len(hs)-1) for n, hs in m['holders'].items())
        previous = -1
        for index, e in enumerate(r['evaluations']):
            c = e['communication']; assert math.isfinite(e['loss']) and e['target_count'] == 131072
            assert e['estimated_training_flops'] == e['step']*cost
            assert e['training_target_exposures'] == e['step']*1024
            assert e['realized_training_compute_fraction'] == e['step']*cost/BUDGET
            assert e['desired_training_compute_fraction'] == index/16
            assert c['application_bytes'] == sum(c['by_category'].values()) > previous
            previous = c['application_bytes']
            assert c['payload_by_category'].get('training_tensor', 0) == e['step']//h*payload
            assert c['payload_by_category']['snapshot_evaluation'] == (index+1)*4*m['P']
            assert c['favorable_full_baseline_bytes'] == c['application_bytes']-c['by_category']['snapshot_evaluation']
        assert r['last_checkpoint']['state_hash'] == r['evaluations'][-1]['state_hash']
        assert r['last_checkpoint']['step'] == steps
        assert all(s['pressure_level'] == 1 for s in r['resources'])
        assert r['max_sampled_aggregate_rss_upper_bound'] < 10*1024**3
        if r.get('test_status') == 'complete':
            t = r['test']; assert t['step'] == steps and t['complete_endpoint'] and t['reuse_of_seen_holdout']
            assert t['target_count'] == 1281920 and t['addendum_freeze_sha256'] == digest
        completed.append(r['id'])
    analysis_path = HERE/'analysis.json'
    if analysis_path.exists():
        analysis = read(analysis_path); lookup = {(r['config']['arm'], r['config']['seed']): r for r in rows}
        for arm, results in analysis['comparisons'].items():
            for baseline, result in results['test_quality'].items():
                if result['status'] != 'complete': continue
                differences = [lookup[arm,s]['test']['loss']-lookup[baseline,s]['test']['loss'] for s in (1,2,3)]
                upper = statistics.mean(differences)+1.885618084*statistics.stdev(differences)/math.sqrt(3)
                assert differences == result['differences'] and abs(upper-result['upper_one_sided_90']) < 1e-14
                assert result['passes'] == (upper <= .02 and max(differences) <= .04)
            claims = list(results['best_D_bytes'].items())
            for comparison in results['individual_D_bytes'].values(): claims.extend(comparison.items())
            for policy, claim in claims:
                for pair in claim['pairs']:
                    if pair['status'] != 'complete': continue
                    c = crossing(lookup[arm,pair['seed']]); b = crossing(lookup[pair['comparator'],pair['seed']])
                    key = 'favorable_full_baseline_bytes' if policy == 'favorable' else 'application_bytes'
                    assert pair['C_bytes'] == c['communication']['application_bytes']
                    assert pair['baseline_bytes'] == b['communication'][key]
                    assert pair['ratio'] == pair['C_bytes']/pair['baseline_bytes']
    endpoint_path = HERE/'endpoint_summary.json'
    if endpoint_path.exists():
        summary = read(endpoint_path)
        lookup = {(r['config']['arm'], r['config']['seed']): r for r in rows}
        for comparison in summary['comparisons']:
            for pair in comparison['pairs']:
                c = lookup[comparison['combined'], pair['seed']]['communication']
                d = lookup[comparison['baseline'], pair['seed']]['communication']
                assert pair['C_final_bytes'] == c['application_bytes']
                assert pair['D_final_bytes'] == d['application_bytes']
                assert pair['D_favorable_final_bytes'] == d['application_bytes']-d['by_category']['snapshot_evaluation']
                assert pair['common_ratio'] == c['application_bytes']/d['application_bytes']
                assert pair['favorable_ratio'] == c['application_bytes']/pair['D_favorable_final_bytes']
        for arm, claim in summary['arms'].items():
            selected = [lookup[arm, seed] for seed in (1, 2, 3)]
            assert claim['mean_test_loss'] == statistics.mean(r['test']['loss'] for r in selected)
            assert claim['mean_all_in_application_bytes'] == statistics.mean(
                r['communication']['application_bytes']+r['test']['communication']['application_bytes'] for r in selected)
    return {'completed_checked': len(completed), 'ids': completed, 'analysis_checked': analysis_path.exists()}


if __name__ == '__main__':
    print(json.dumps(check(), indent=2))

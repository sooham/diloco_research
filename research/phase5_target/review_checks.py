"""Independent standard-library audit of source, stopping, costs and decisions."""
from hashlib import sha256
import json
import math
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
B = 17894645301248
Q = 2.051837249174714


def read(path):
    return json.loads(path.read_text())


def crossing(row):
    for a, b in zip(row['evaluations'], row['evaluations'][1:]):
        if all(math.isfinite(e['loss']) and e['loss'] <= Q for e in (a, b)):
            return b
    return None


def check():
    freeze = read(HERE/'freeze.json')
    digest = sha256((HERE/'freeze.json').read_bytes()).hexdigest()
    assert freeze['status'] == 'approved' and freeze['schedule_flop_budget'] == B
    assert freeze['maximum_training_flops'] == 2*B and freeze['Q'] == Q
    for name, expected in {**freeze['runtime_source']['sources'], **freeze['history_sha256']}.items():
        assert sha256((ROOT/name).read_bytes()).hexdigest() == expected, name
    rows = [read(p) for p in sorted((HERE/'results').glob('*.json'))]
    for r in rows:
        if r['status'] != 'complete':
            assert not r.get('accounting_complete')
            continue
        assert r['runtime_source'] == freeze['runtime_source'] and r['freeze_sha256'] == digest
        assert r['accounting_complete'] and r['data_manifest']['hash'] == freeze['data_hash']
        m = r['manifest']; h = m['H']; blocks = 4 if r['config']['arm'] == 'C32' else 6
        sizes = {n: math.prod(s) for n, s in m['shapes'].items()}
        forward = 4*(blocks*(8*2*128*128**2+4*2*128*128*512+4*2*128**2*128)+2*2*128*128*256)
        cost = 3*forward+16*sum(m['P_i'])+sum(sizes[n]*(8*len(hs)+1)/h for n, hs in m['holders'].items())
        cap = h*int(2*B//(h*cost)); grid = [h*int(k*B//(16*h*cost)) for k in range(33)]
        assert cost == r['estimated_flops_per_training_step']
        assert m['compute_schedule'] == {'budget': B, 'per_step': int(cost)}
        assert r['config']['steps'] == cap and cap*cost <= 2*B < (cap+h)*cost
        evaluations = r['evaluations']; steps = r['steps_completed']
        assert [e['step'] for e in evaluations] == grid[:len(evaluations)]
        assert steps == r['consumed_steps'] == evaluations[-1]['step'] == r['last_checkpoint']['step']
        assert r['last_checkpoint']['state_hash'] == evaluations[-1]['state_hash']
        hit = crossing(r)
        if hit:
            assert hit == evaluations[-1] and r['target_status'] == 'attained'
        else:
            assert steps == cap and r['target_status'] == 'right_censored'
        payload = 8*sum(sizes[n]*(len(hs)-1) for n, hs in m['holders'].items())
        previous = -1
        for i, e in enumerate(evaluations):
            c = e['communication']
            assert math.isfinite(e['loss']) and e['target_count'] == 131072
            assert e['estimated_training_flops'] == e['step']*cost
            assert e['training_target_exposures'] == e['step']*1024
            assert e['desired_training_compute_fraction'] == i/16
            assert c['application_bytes'] == sum(c['by_category'].values()) > previous
            previous = c['application_bytes']
            assert c['payload_by_category'].get('training_tensor', 0) == e['step']//h*payload
            assert c['payload_by_category']['snapshot_evaluation'] == (i+1)*4*m['P']
            assert c['favorable_full_baseline_bytes'] == c['application_bytes']-c['by_category']['snapshot_evaluation']
        assert r['communication']['application_bytes'] >= previous
        assert r['estimated_training_flops'] == steps*cost
        assert r['training_target_exposures'] == steps*1024
        assert r['unique_training_segments'] == steps*8
        assert r['max_sampled_aggregate_rss_upper_bound'] < 10*1024**3
        if r.get('test_status') == 'complete':
            t = r['test']
            assert t['step'] == steps and t['complete_endpoint'] == bool(hit)
            assert t['target_count'] == 1281920 and t['reuse_of_seen_holdout']
    analysis_path = HERE/'analysis.json'
    if analysis_path.exists():
        analysis = read(analysis_path); lookup = {(r['config']['arm'], r['config']['seed']): r for r in rows}
        comparisons = analysis['comparisons']
        for arm, result in comparisons['test_quality'].items():
            if result['status'] != 'complete': continue
            diffs = [lookup['C32', s]['test']['loss']-lookup[arm, s]['test']['loss'] for s in (4, 5, 6)]
            upper = statistics.mean(diffs)+1.885618084*statistics.stdev(diffs)/math.sqrt(3)
            assert abs(upper-result['upper_one_sided_90']) < 1e-14
            assert result['passes'] == (upper <= .02 and max(diffs) <= .04)
        groups = [(comparisons['best_D_bytes'], False), (comparisons['completed_stop_best_D_bytes'], True)]
        groups += [(g, False) for g in comparisons['individual_D_bytes'].values()]
        for group, stopped in groups:
            for policy, result in group.items():
                ratios = []
                for pair in result['pairs']:
                    if pair['status'] != 'complete': continue
                    seed = pair['seed']; c = lookup['C32', seed]; d = lookup[pair['comparator'], seed]
                    ct = c['communication'] if stopped else crossing(c)['communication']
                    dt = d['communication'] if stopped else crossing(d)['communication']
                    denominator = dt['application_bytes']-(dt['by_category']['snapshot_evaluation'] if policy == 'favorable' else 0)
                    ratio = ct['application_bytes']/denominator; ratios.append(ratio)
                    assert pair['C_bytes'] == ct['application_bytes'] and pair['baseline_bytes'] == denominator
                    assert pair['ratio'] == ratio
                if len(ratios) == 3:
                    assert result['median'] == statistics.median(ratios)
                    if not stopped: assert result['passes'] == (statistics.median(ratios) <= .8 and max(ratios) < 1)
        required = list(comparisons['test_quality'].values())+list(comparisons['best_D_bytes'].values())
        decision = 'failed' if any(r.get('passes') is False for r in required) else ('passed' if all(r.get('passes') is True for r in required) else 'incomplete')
        assert analysis['primary_screen'] == decision
    return {'reports_checked': len(rows), 'analysis_checked': analysis_path.exists()}


if __name__ == '__main__':
    print(json.dumps(check(), indent=2))

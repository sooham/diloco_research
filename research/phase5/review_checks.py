"""Independent stdlib checks of public Phase 5 reports; no training imports.

Run: python3 research/phase5/review_checks.py
Incomplete attempts remain visible and are not treated as successful evidence.
"""
from hashlib import sha256
import json
from pathlib import Path
import statistics
import math

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def check_reports():
    frozen = read(HERE / 'freeze.json')
    target = ROOT / 'research/phase4/quality_target.json'
    assert sha256(target.read_bytes()).hexdigest() == frozen['quality_target_sha256']
    assert read(target)['Q_nats_per_target_byte'] == 2.051837249174714
    assert read(HERE / 'implementation_gate.json')['runtime_source'] == frozen['runtime_source']
    reports = [read(p) for p in sorted((HERE / 'results').glob('*.json'))]
    checked = []
    for r in reports:
        if r['status'] != 'complete' or not r.get('accounting_complete'):
            continue
        cfg, manifest = r['config'], r['manifest']
        assert r['runtime_source'] == frozen['runtime_source'], r['id']
        assert r['data_manifest']['hash'] == frozen['data_hash'], r['id']
        assert r['steps_completed'] == r['consumed_steps'] == cfg['steps'], r['id']
        assert manifest['P'] == 1239040
        # Independent scalar count from actual named tensor shapes and holders.
        sizes = {name: math.prod(shape) for name, shape in manifest['shapes'].items()}
        payload_per_round = 8 * sum(sizes[n] * (len(hs) - 1)
                                    for n, hs in manifest['holders'].items())
        assert payload_per_round == manifest['training_payload_bytes_per_round']
        assert sum(sizes.values()) == manifest['P']
        previous_bytes = -1
        for index, evaluation in enumerate(r['evaluations']):
            cost = evaluation['communication']
            assert math.isfinite(evaluation['loss'])
            assert evaluation['target_count'] == 131072
            assert cost['application_bytes'] == sum(cost['by_category'].values())
            assert cost['application_bytes'] > previous_bytes
            previous_bytes = cost['application_bytes']
            assert cost['payload_by_category'].get('training_tensor', 0) == (
                evaluation['step'] // manifest['H'] * payload_per_round)
            assert cost['payload_by_category']['snapshot_evaluation'] == (
                (index + 1) * 4 * manifest['P'])
            assert evaluation['training_target_exposures'] == evaluation['step'] * 1024
            assert cost['favorable_full_baseline_bytes'] == (
                cost['application_bytes'] - cost['by_category']['snapshot_evaluation'])
        final = r['communication']
        assert final['application_bytes'] == sum(final['by_category'].values())
        assert final['application_bytes'] >= previous_bytes
        assert final['payload_by_category']['training_tensor'] == (
            cfg['steps'] // manifest['H'] * payload_per_round)
        assert final['payload_by_category']['snapshot_evaluation'] == (
            r['snapshot_count'] * 4 * manifest['P'])
        assert sum(e['application_bytes'] for e in final['endpoints_current_process'].values()) == final['application_bytes']
        assert r['last_checkpoint']['step'] == cfg['steps']
        if r['evaluations'][-1]['step'] == cfg['steps']:
            assert r['last_checkpoint']['state_hash'] == r['evaluations'][-1]['state_hash']
        assert all(s['pressure_level'] == 1 for s in r['resources'])
        assert r['max_sampled_aggregate_rss_upper_bound'] < 10 * 1024**3
        checked.append(r['id'])
    return reports, checked


def first_crossing(run):
    rows = [e for e in run['evaluations'] if e['split'] == 'monitor']
    for a, b in zip(rows, rows[1:]):
        if b['step'] - a['step'] == 128 and max(a['loss'], b['loss']) <= 2.051837249174714:
            return b
    return None


def check_decisions(reports):
    path = HERE / 'analysis.json'
    if not path.exists():
        return 'not yet available'
    result = read(path)
    rows = [r for r in reports if r['config']['stage'] == 'confirmation']
    by_key = {}
    for r in rows:
        key = (r['config']['arm'], r['config']['seed'])
        by_key.setdefault(key, []).append(r)
    comparisons = 0
    for arm in ('C32', 'C8'):
        decision = result['decisions'][arm]
        for baseline in ('D8', 'D32'):
            claim = decision['quality'][baseline]
            if claim['status'] != 'complete':
                continue
            differences = []
            for seed in (1, 2, 3):
                a, b = by_key[arm, seed], by_key[baseline, seed]
                assert len(a) == len(b) == 1
                for r in a + b:
                    assert r['status'] == r['test_status'] == 'complete'
                    assert r['steps_completed'] == 2048 and r['test']['complete_endpoint']
                differences.append(a[0]['test']['loss'] - b[0]['test']['loss'])
            upper = statistics.mean(differences) + 1.885618084 * statistics.stdev(differences) / math.sqrt(3)
            assert claim['differences'] == differences
            assert abs(claim['upper_one_sided_90'] - upper) < 1e-14
            assert claim['passes'] == (upper <= .02 and max(differences) <= .04)
            comparisons += 1
        # Verify every reported pair, including partial/censored aggregates.
        def check_pairs(claim, favorable=False):
            for pair in claim.get('pairs', []):
                seed = pair['seed']
                c = first_crossing(by_key[arm, seed][0])
                b = first_crossing(by_key[pair['comparator'], seed][0])
                assert c is not None and b is not None
                key = 'favorable_full_baseline_bytes' if favorable else 'application_bytes'
                assert pair['C_bytes'] == c['communication']['application_bytes']
                assert pair['baseline_bytes'] == b['communication'][key]
                assert pair['ratio'] == pair['C_bytes'] / pair['baseline_bytes']
        check_pairs(decision['common_policy_bytes'])
        check_pairs(decision['favorable_full_baseline_bytes'], True)
        check_pairs(decision['versus_OSP'])
        for comparison in decision['narrower_D_comparisons'].values():
            check_pairs(comparison['common'])
            check_pairs(comparison['favorable'], True)
        for key, favorable in [('common_policy_bytes', False), ('favorable_full_baseline_bytes', True)]:
            claim = decision[key]
            if claim['status'] != 'complete':
                continue
            ratios = []
            for seed in (1, 2, 3):
                selected = [by_key[name, seed] for name in (arm, 'D8', 'D32')]
                assert all(len(v) == 1 and v[0]['accounting_complete'] for v in selected)
                crossings = [first_crossing(v[0]) for v in selected]
                assert all(crossings)
                denominator_key = 'favorable_full_baseline_bytes' if favorable else 'application_bytes'
                denominator = min(e['communication'][denominator_key] for e in crossings[1:])
                ratios.append(crossings[0]['communication']['application_bytes'] / denominator)
            assert claim['median'] == statistics.median(ratios)
            assert claim['passes'] == (statistics.median(ratios) <= .8 and max(ratios) < 1)
            comparisons += 1
    return comparisons


if __name__ == '__main__':
    reports, checked = check_reports()
    print(json.dumps({'completed_reports_checked': len(checked), 'ids': checked,
                      'decision_comparisons_checked': check_decisions(reports)}, indent=2))

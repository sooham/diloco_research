"""Predeclared descriptive screen and complete cost/curve artifacts."""
from html import escape
import json
import math
import statistics
from .study import DIRECTORY, reports, to_quality, paired_quality, Q_PATH


def byte_screen(rows, arm, favorable=False, comparator='best_D'):
    ratios = []; pairs = []
    for seed in (1, 2, 3):
        names = [arm, 'D8', 'D32'] if comparator == 'best_D' else [arm, comparator]
        runs = {}
        for name in names:
            found = [r for r in rows if r['config']['arm'] == name and r['config']['seed'] == seed and r['config']['stage'] == 'confirmation']
            if len(found) != 1 or not found[0].get('accounting_complete') or not to_quality(found[0]): return {'status': 'incomplete', 'pairs': pairs}
            runs[name] = to_quality(found[0])
        cost = lambda name: runs[name]['communication']['favorable_full_baseline_bytes' if favorable and name.startswith('D') else 'application_bytes']
        comparison = min(names[1:], key=cost)
        ratio = cost(arm)/cost(comparison); ratios.append(ratio)
        pairs.append({'seed': seed, 'comparator': comparison, 'C_bytes': cost(arm), 'baseline_bytes': cost(comparison), 'ratio': ratio})
    return {'status': 'complete', 'pairs': pairs, 'median': statistics.median(ratios), 'range': [min(ratios), max(ratios)],
            'passes': statistics.median(ratios) <= .8 and max(ratios) < 1.}


def plot(rows, xkey, path):
    colors = {'R': '#666666', 'O': '#8e44ad', 'D8': '#2864b4', 'D32': '#1b998b', 'C8': '#e8922f', 'C32': '#c83d3d'}
    points = []
    for run in rows:
        if run['config']['stage'] != 'confirmation': continue
        xy = []
        for e in run['evaluations']:
            x = e['communication']['application_bytes'] if xkey == 'application_bytes' else e[xkey]
            xy.append((x, e['loss']))
        points.append((run['config']['arm'], run['config']['seed'], xy))
    if not points: return
    xmax = max(x for _, _, series in points for x, _ in series)
    ymin = min(y for _, _, series in points for _, y in series)-.05
    ymax = max(y for _, _, series in points for _, y in series)+.05
    px = lambda x: 70+750*x/max(1,xmax)
    py = lambda y: 440-360*(y-ymin)/(ymax-ymin)
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="900" height="520" viewBox="0 0 900 520">',
           '<rect width="900" height="520" fill="white"/>', '<g font-family="sans-serif" font-size="12" fill="#222">',
           f'<text x="70" y="25">Full-model monitor loss versus {escape(xkey.replace("_", " "))}; seeds 1, 2, 3</text>']
    for j in range(6):
        x = xmax*j/5; y = ymin+(ymax-ymin)*j/5
        svg.extend([f'<path d="M{px(x):.1f},80 V440" stroke="#eee"/>', f'<text x="{px(x):.1f}" y="462">{x:.3g}</text>',
                    f'<path d="M70,{py(y):.1f} H820" stroke="#eee"/>', f'<text x="15" y="{py(y):.1f}">{y:.3f}</text>'])
    q = json.loads(Q_PATH.read_text())['Q_nats_per_target_byte']
    svg.append(f'<path d="M70,{py(q):.1f} H820" stroke="#333" stroke-dasharray="3 3"/><text x="825" y="{py(q):.1f}">Q</text>')
    for arm, seed, series in points:
        svg.append(f'<polyline fill="none" stroke="{colors[arm]}" stroke-width="1.4" opacity=".8" stroke-dasharray="{["none","6 3","2 3"][seed-1]}" points="'+ ' '.join(f'{px(x):.1f},{py(y):.1f}' for x,y in series)+'"/>')
    for index, (arm,color) in enumerate(colors.items()): svg.append(f'<text x="{80+index*120}" y="495" fill="{color}">{arm}</text>')
    svg.append('</g></svg>'); path.write_text('\n'.join(svg))


def analyze():
    rows = reports(); costs = []
    for run in rows:
        if run['config']['stage'] not in ('confirmation', 'ablation', 'diagnosis'): continue
        target = to_quality(run)
        entry = {'id': run['id'], 'arm': run['config']['arm'], 'seed': run['config']['seed'], 'stage': run['config']['stage'],
                 'status': run['status'], 'steps': run['steps_completed'], 'final_monitor': run['evaluations'][-1]['loss'],
                 'test_loss': run.get('test', {}).get('loss'), 'test_status': run.get('test_status', 'not evaluated'),
                 'quality_target': 'reached' if target else 'not reached', 'to_Q': target,
                 'last_measured_cost': run.get('communication'),
                 'training_attempt_elapsed_seconds': run.get('training_attempt_elapsed_seconds', run['elapsed_seconds']),
                 'end_to_end_including_final_test_seconds': run.get('end_to_end_including_final_test_seconds'),
                 'training_target_exposures': run.get('training_target_exposures'),
                 'accounting_complete': run.get('accounting_complete', False)}
        costs.append(entry)
    decisions = {}
    for arm in ('C32', 'C8'):
        quality = {d: paired_quality(rows, arm, d) for d in ('D8', 'D32')}
        common, favorable = byte_screen(rows, arm), byte_screen(rows, arm, True)
        complete = all(q['status'] == 'complete' for q in quality.values()) and common['status'] == favorable['status'] == 'complete'
        passed = complete and all(q['passes'] for q in quality.values()) and common['passes'] and favorable['passes']
        decisions[arm] = {'role': 'primary' if arm == 'C32' else 'secondary', 'quality': quality, 'common_policy_bytes': common,
                          'favorable_full_baseline_bytes': favorable, 'versus_OSP': byte_screen(rows, arm, comparator='O'),
                          'narrower_D_comparisons': {d: {'common': byte_screen(rows, arm, comparator=d), 'favorable': byte_screen(rows, arm, True, comparator=d)} for d in ('D8', 'D32')},
                          'decision': 'positive local screen' if passed else ('screen not passed' if complete else 'incomplete or censored screen'),
                          'joint_memory': 'not established; sampled native allocator diagnostics do not cover every inner step'}
    confirmation = [r for r in rows if r['config']['stage'] == 'confirmation']
    c = next((r for r in confirmation if r['config']['arm'] == 'C32'), None)
    matched = []
    if c:
        budget = json.loads((DIRECTORY/'freeze.json').read_text())['compute_matched_training_flops']
        for run in confirmation:
            allowed = [e for e in run['evaluations'] if e['estimated_training_flops'] <= budget]
            if allowed:
                last = allowed[-1]
                matched.append({'id': run['id'], 'budget': budget, 'step': last['step'], 'monitor_loss': last['loss'],
                                'actual_training_flops': last['estimated_training_flops'], 'training_target_exposures': last['training_target_exposures']})
    result = {'target': json.loads(Q_PATH.read_text())['Q_nats_per_target_byte'], 'costs': costs, 'decisions': decisions,
              'compute_matched': matched, 'all_attempts': [{'id': r['id'], 'status': r['status'], 'reason': r['reason']} for r in rows]}
    (DIRECTORY/'analysis.json').write_text(json.dumps(result, indent=2, sort_keys=True)+'\n')
    for key in ('application_bytes', 'training_target_exposures', 'estimated_total_flops', 'elapsed_seconds'):
        plot(rows, key, DIRECTORY/f'loss_vs_{key}.svg')
    return result


if __name__ == '__main__':
    result = analyze(); print(json.dumps(result['decisions'], indent=2))

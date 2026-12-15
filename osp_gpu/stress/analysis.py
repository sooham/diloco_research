"""Match full-model losses at training-only budgets on the recorded grid."""
import math
from statistics import mean, median, stdev

from .plan import P, profile

RULE = P['analysis']
TRAINING_FIELDS = ('training', 'flops', 'tokens')
MONITOR_RANK = P['evaluation']['partial_model_rank']


def reconcile(cfg, counters, rounds, monitors):
    histogram = counters['nccl_size_histogram']
    training = cfg['nccl_training_operand_bytes_per_round'] * rounds
    missing = [k for k, ranks in cfg['holders'].items() if MONITOR_RANK not in ranks]
    payload = sum(4 * math.prod(cfg['shapes'][k]) for k in missing) * monitors
    monitoring = 2 * payload
    if (training != counters['nccl_training_operand_bytes']
            or monitoring != cfg['nccl_monitor_operand_bytes_per_evaluation'] * monitors
            or payload != counters.get('nccl_monitor_send_bytes', 0)
            or payload != counters.get('nccl_monitor_receive_bytes', 0)
            or 2 * len(missing) * monitors != counters.get('nccl_monitor_calls', 0)
            or monitoring != counters.get('nccl_monitor_operand_bytes', 0)
            or training + monitoring != counters['nccl_collective_operand_bytes']
            or sum(histogram.values()) != counters['nccl_collective_calls']
            or sum(int(k)*v for k, v in histogram.items()) != training + monitoring
            or sum(counters['by_category'].values()) != counters['socket_application_bytes']):
        raise ValueError('unreconciled communication counters')


def curve(report, interval=200):
    """Training counters stop at the observed step. Diagnostics include step zero,
    and the final save at a completed endpoint. They never enter training scores.
    """
    cfg = report['config']
    costs = profile(cfg)
    result = []
    previous, omitted = 0, 0
    evaluation_flops = diagnostic_flops = evaluation_tokens = diagnostic_tokens = 0
    for e in report['evaluations']:
        step, comm = e['step'], e['communication']
        frames = comm['by_category'].get('snapshot_evaluation', 0)
        if step % interval:
            # Leave inspection/control framing unchanged. Only known evaluation
            # frames and the modeled point-to-point sends are removed.
            omitted += frames - previous
            previous = frames
            continue
        previous = frames
        final = step == report['steps']
        actual = report['communication'] if final else comm
        sockets = actual['socket_application_bytes'] - omitted
        train = costs['modeled_per_sync'] * (step // cfg['H'])
        monitor = costs['modeled_per_monitor'] * (len(result)+1)
        memory = report['resources'] if final else e['resources']
        evaluation_flops += e['estimated_evaluation_flops']
        diagnostic_flops += e.get('estimated_diagnostic_flops', 0)
        evaluation_tokens += e['target_count']
        diagnostic_tokens += e.get('diagnostic_target_count', 0)
        train_operands = actual['nccl_training_operand_bytes']
        monitor_operands = costs['operands_per_monitor']*(len(result)+1)
        result.append(dict(step=step, loss=e['loss'], perplexity=e['perplexity'],
                           tokens=step*costs['tokens_per_step'], rounds=step//cfg['H'], flops=e['estimated_training_flops'],
                           seconds=report['wall_seconds'] if final else e['elapsed_run_seconds'],
                           peak=max(v['cuda_peak_allocated'] for v in memory.values()),
                           training=train, monitoring=monitor, socket=sockets, total=train+monitor+sockets,
                           evaluation_flops=evaluation_flops, diagnostic_flops=diagnostic_flops,
                           operands_training=train_operands, operands_monitor=monitor_operands,
                           operands_plus_socket=train_operands + monitor_operands + sockets,
                           evaluation_tokens=evaluation_tokens, diagnostic_tokens=diagnostic_tokens))
    return result


def hit(points, q):
    return next((b for a, b in zip(points, points[1:]) if max(a['loss'], b['loss']) <= q), None)


def training_hit(report, q, interval=200):
    """Keep validation quality, but exclude every cost of measuring it."""
    point = hit(curve(report, interval), q)
    if point is None:
        return None
    return {k: point[k] for k in ('step', 'loss', 'rounds', *TRAINING_FIELDS, 'operands_training')}


def calibrate(stage, reports):
    rule = P['calibration']
    losses = {}
    for n in (1, 2, 3):
        name = stage + str(n)
        values = [e['loss'] for e in reports[name]['evaluations'] if e['step'] == rule['step']]
        if len(values) != 1 or not math.isfinite(values[0]):
            raise ValueError('missing or invalid calibration observation')
        losses[name] = values[0]
    return dict(losses=losses, q=median(losses.values()) + rule['offset'])


def select(stage, reports, q):
    scores = {stage + str(n): training_hit(reports[stage + str(n)], q) for n in range(4, 10)}
    ranked = sorted((v['training'], v['flops'], v['tokens'], name) for name, v in scores.items() if v)
    return dict(winner=ranked[0][-1] if ranked else None, candidates=scores,
                communication_basis=RULE['communication_basis'], selection_order=RULE['selection_order'])


def within(points, field, budget):
    if field not in (*TRAINING_FIELDS, 'operands_training'):
        raise ValueError('comparison requires a training budget')
    tolerance = RULE['flop_rounding_relative'] if field == 'flops' else 0
    best = next((p for p in reversed(points) if p[field] <= budget*(1+tolerance)), None)
    if best is None:
        return None
    return dict(step=best['step'], loss=best['loss'], actual=best[field], difference=best[field]-budget)


def screening(stage, reports, q):
    curves = {name: curve(r) for name, r in reports.items()}
    d100 = {p['step']: p for p in curves[stage+'2']}
    budgets = dict(flops=[d100[2400]['flops']*f for f in RULE['flop_fractions']],
                   tokens=[d100[s]['tokens'] for s in RULE['token_steps']])
    for field in ('training', 'operands_training'):
        budgets[field] = [d100[s][field] for s in RULE['communication_steps']]
    iso = {field: [dict(budget=b, arms={k: within(c, field, b) for k, c in curves.items()})
                   for b in values] for field, values in budgets.items()}
    sensitivity = {}
    for interval in [200, *RULE['sensitivity_intervals']]:
        costs = {k: training_hit(r, q, interval) for k, r in reports.items()}
        successes = [k for k in (stage+'1', stage+'2', stage+'3') if costs[k]]
        best = min((costs[k]['training'] for k in successes), default=None)
        sensitivity[interval] = dict(references=successes, complete_references=len(successes)==3,
            modeled_counterfactual=interval != 200,
            to_q={k: None if not v else dict(v, ratio_vs_available=v['training']/best if best else None)
                  for k, v in costs.items()})
    return dict(curves=curves, iso=iso, to_q=sensitivity, communication_basis=RULE['communication_basis'])


def paired(differences):
    upper = mean(differences) + RULE['t90'] * stdev(differences)/math.sqrt(3)
    return dict(differences=differences, upper=upper,
                passed=upper <= RULE['max_upper_loss'] and max(differences) <= RULE['max_paired_loss'])


def study_decision(small, large):
    if 'incomplete' in (small, large):
        return 'Restrict conclusions to completed comparisons. No generalization claim.'
    return {(True, True): 'Consider longer and multi-machine evaluation.',
            (True, False): 'Investigate scaling limitations.',
            (False, True): 'Investigate the architecture-dependent advantage.',
            (False, False): 'Deprioritize this fixed-mask approach for the tested budgets.'}[
                small == 'pass', large == 'pass']


def decisions(stage, winner, q, reports, holdouts):
    if not winner:
        return dict(status='no eligible combined screen')
    rows, differences = {}, {i: [] for i in (1, 2, 3)}
    for seed in P['confirmation_seeds']:
        names = [f'D-{stage}-{seed}-{stage}{i}' for i in (1, 2, 3)] + [f'D-{stage}-{seed}-{winner}']
        hits = {k: training_hit(reports[k], q) if k in reports else None for k in names}
        eligible = [k for k in names[:3] if hits[k]]
        best = min(eligible, key=lambda k: hits[k]['training'], default=None)
        combined = hits[names[-1]]
        ratios = {f: combined[f]/hits[best][f] for f in TRAINING_FIELDS} if best and combined else None
        rows[seed] = dict(cheapest=best, eligible=eligible, ratios_vs_available=ratios, observations=hits,
                          missing_runs=[k for k in names if k not in reports],
                          capped_misses=[k for k in names if k in reports and not hits[k]],
                          missing_holdouts=[k for k in names if k not in holdouts])
        if combined and len(eligible) == 3 and all(k in holdouts for k in names):
            for i, name in enumerate(names[:3], 1):
                differences[i].append(holdouts[names[-1]]-holdouts[name])
            d200 = hits[names[2]]
            rows[seed]['d200_dominates'] = (all(d200[f] <= combined[f] for f in ('training','flops','loss'))
                                             and holdouts[names[2]] <= holdouts[names[-1]])
    if len(differences[1]) != 3:
        complete = all(len(r['eligible']) == 3 and not r['missing_runs'] and not r['missing_holdouts']
                       for r in rows.values())
        return dict(status='combined missed target within cap' if complete else 'incomplete', seeds=rows)
    quality = {stage+str(i): paired(ds) for i, ds in differences.items()}
    ratios = [v['ratios_vs_available'] for v in rows.values()]
    medians = {key: median(row[key] for row in ratios) for key in ratios[0]}
    communication = (medians['training'] <= RULE['max_median_bytes_ratio']
                     and all(row['training'] < 1 for row in ratios))
    resources = all(medians[k] <= RULE['max_median_'+k+'_ratio'] for k in ('flops', 'tokens'))
    passed = communication and resources and all(v['passed'] for v in quality.values())
    verdict = ('no median advantage' if medians['training'] >= 1 else
               'threshold met' if communication else 'insufficient savings')
    return dict(status='pass' if passed else 'screen failed', seeds=rows, medians=medians, savings=verdict,
                communication_pass=communication, resources_pass=resources, paired_quality=quality,
                d200_dominates_all_seeds=all(row['d200_dominates'] for row in rows.values()))

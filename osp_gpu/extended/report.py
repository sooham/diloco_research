"""Independent offline Stage E verification, training-only tables, figures and written evidence."""
import argparse
import json
from pathlib import Path

from ..scripts.stress_report import read, read_observations, require, tables, verify_run
from ..utils import file_hash
from .analysis import analyze


def load(base, scale):
    plan = read(base/'protocol/matrix.json')
    protocol = plan['protocol']
    rules = protocol['analysis']
    frozen = read(base/'protocol'/f'{scale}-Q.json')
    data = read(base/'protocol/data.json')
    manifest = read(base/'protocol/manifest.json')
    expected = read(Path(__file__).with_name('protocol.json'))
    require(all(protocol[key] == value for key, value in expected.items())
            and data['segments']['train'] >= 640000 and data['usable_training_targets'] >= 655360000
            and manifest['hash'] == data['hash'], 'Stage E protocol or capacity mismatch')
    profiles = plan['screens']
    curves, diagnostics, resources = {}, [], []
    for slot, p in profiles.items():
        folder = base/'runs'/slot
        if not folder.exists():
            continue
        report = verify_run(base, plan, slot, data['hash'])
        require(not report['quality_target_attained'] and p['scale'] == scale
                and report['config']['checkpoint_layout'] == 'weights', f'wrong endpoint for {slot}')
        spec = read(folder/'run.json')
        require(spec['run']['evaluation_interval']==400 and spec['run']['quality_target'] is None
                and spec['run']['steps'] == spec['run']['checkpoint_interval'] == 10000
                and spec['dataset']['splits']['train']['files'] ==
                [f'en/c4-train.{i:05d}-of-01024.json.gz' for i in range(4)], f'{slot} changed run')
        attempt = read(folder/'attempt.json')
        session, = read(folder/'ledger.json')['sessions']
        require(session['exit_code'] == 0 and session['status'] == 'complete' and session['reason'] is None
                and attempt['elapsed'] <= attempt['limit'], f'{slot} invalid session')
        manifest_record = read(folder/'checkpoint-manifest.json')
        require(manifest_record['config'] == report['config'] and manifest_record['step'] == 10000
                and manifest_record['round'] == report['round']
                and manifest_record['snapshot_count'] == (26 if p['coverage'] < 1 else 0)
                and set(manifest_record['files']) == {f'worker-{i}.pt' for i in range(4)},
                f'{slot} invalid checkpoint')
        if p['coverage']==1:
            require(frozen['reports'][slot]==file_hash(folder/'report.json'), 'reference hash mismatch')
        curves[slot] = []
        for point, diag in read_observations(base, slot, report, p, 400):
            curves[slot].append(point)
            diagnostics.append(diag)
        resources.append(dict(slot=slot, seconds=attempt['elapsed'],
                              peak_allocated=max(x['cuda_peak_allocated'] for x in report['resources'].values()),
                              peak_reserved=max(x['cuda_peak_reserved'] for x in report['resources'].values()),
                              checkpoint_bytes=sum(v['bytes'] for v in manifest_record['files'].values())))
    values = analyze(scale, profiles, curves, frozen, rules)
    return profiles, curves, frozen, rules, dict(**values, diagnostics=diagnostics, resources=resources)


def fmt(value, digits=4, divisor=1):
    return '—' if value is None else f'{value/divisor:,.{digits}f}'


def ratio(value):
    return '—' if value is None else f'{value:.3f}×'


def label(slot):
    return '—' if not slot else f'E{int(slot[-2:])}'


def markdown(base, scale, data, plots):
    costs = data['to_q']
    q4 = [p for p in costs if p['target']=='Q4']
    first = q4[0]
    best = next((p for p in q4 if p['slot']==first['best_combined']), None)
    lines = [f'# Stage E · {scale} · English C4 · seed 101', '']
    if best is None:
        lines.append('No available combined trajectory qualified at Q4.')
    else:
        lines.append(f"**{label(best['slot'])} · {best['coverage']:.0%} H{best['H']}** used the least modeled "
                     f"training transfer among combined arms reaching Q4, at {best['step']:,} updates "
                     f"and {best['training']/1e9:.2f} GB. It scored {best['loss']:.5f} nats/token.")
    if first['complete_references'] and first['complete_candidates']:
        passing = [label(r['slot']) for r in q4 if r['passed']]
        lines.append(f"All four references qualified. The cheapest was {label(first['reference'])} "
                     f"with {first['ref_training']/1e9:.2f} GB. "
                     f"{', '.join(passing) if passing else 'No combined arm'} met all three Q4 thresholds.")
    else:
        lines.append(f"**Incomplete Q4 comparison.** {first['qualified_references']}/4 references qualified. "
                     "Any displayed cost ratio uses only the available qualifying references.")
    lines.extend(['', 'Each trajectory starts from step zero with the expanded four-shard cache. '
                  'This single-seed extension tests whether savings persist at lower losses. '
                  'It uses no holdout data and cannot change the independently selected Stage D candidates.', ''])
    if (base/'FINDINGS.md').is_file():
        lines.extend([(base/'FINDINGS.md').read_text().strip(),''])
    lines.extend(['## Targets and qualifying costs','',
                  'For each target, take the median of four DiLoCo losses at the specified calibration step '
                  'and add 0.02. Count training through the second consecutive observation at or below the target. '
                  'Bold Q4 is primary. Ratios with missing references are partial.','',
                  '| Target | Step | Loss target | D qualified | Cheapest D | Cheapest combined | Transfer ratio |',
                  '|---|---:|---:|---:|---|---|---:|'])
    for target in ('Q1','Q2','Q3','Q4','Q5'):
        rows = [r for r in costs if r['target']==target]
        p = rows[0]
        choice = next((v for v in rows if v['slot']==p['best_combined']),None)
        lines.append(f"| {'**Q4**' if target=='Q4' else target} | {p['calibration_step']:,} | {p['q']:.6f} | "
                     f"{p['qualified_references']}/4 | {label(p['reference'])} | {label(p['best_combined'])} | "
                     f"{ratio(choice['training_ratio']) if choice else '—'} |")
    lines.extend(['','### Q4 by configuration','',
                  'The screen requires ratios of at most 0.80 for transfer, 1.10 for training FLOPs and '
                  '1.80 for training targets against the same cheapest qualifying DiLoCo arm. '
                  'The H400 column instead uses only DiLoCo H400 as the reference. The gap is observed loss '
                  'minus the cheapest qualifying reference’s loss. A positive gap means higher loss.','',
                  '| Run | Coverage | H | Step or status | Loss | GB | Transfer | FLOPs | Tokens | Operands | Gap | vs H400 | Screen |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|'])
    h400 = {r['slot']:r['training_ratio'] for r in data['at_q'] if r['primary'] and r['ref_H']==400}
    for p in q4:
        slot = p['slot']
        outcome = {True:'Pass', False:'Unmet', None:'—'}[p['passed']]
        lines.append(f"| [{label(slot)}](runs/{slot}/) | {p['coverage']:.0%} | {p['H']} | "
                     f"{p['step'] or p['status']} | {fmt(p['loss'])} | {fmt(p['training'],2,1e9)} | "
                     f"{ratio(p['training_ratio'])} | {ratio(p['flops_ratio'])} | {ratio(p['tokens_ratio'])} | "
                     f"{ratio(p['operands_ratio'])} | {fmt(p['loss_gap'])} | {ratio(h400.get(slot))} | {outcome} |")
    lines.extend(['','## Quality at fixed training budgets','',
                  'Each eligible arm contributes its latest actual observation inside the limit. '
                  'Only FLOPs allow 0.001% relative rounding tolerance. No losses are interpolated. '
                  'The second transfer comparison excludes trajectories whose full run cannot spend that budget. '
                  'A capped arm may otherwise leave a large share unused.','',
                  '| Budget | Best DiLoCo | Best combined | DiLoCo reaching budget | Combined reaching budget |',
                  '|---|---|---|---|---|'])
    lookup = {(p['metric'],p['scope'],p['index'],p['group'],p['view']): p for p in data['frontiers']}
    for key, row in lookup.items():
        field, scope, _, group, view = key
        if group!='all' or view!='available':
            continue
        amount = row['budget']
        title = (f"{amount/1e15:.2f} PFLOPs" + (' · 75–100%' if scope=='full_75' else ' · all')
                 if field=='flops' else f"{amount/1e9:.2f} GB " + ('payload' if field=='training' else 'operands'))
        cells = []
        for v in ('available','restricted'):
            for g in ('DiLoCo','Combined'):
                x = lookup[(*key[:3],g,v)]
                cells.append(f"{label(x['slot'])} · {x['loss']:.4f}" if x['slot'] else '—')
        lines.append('| ' + ' | '.join([title,*cells]) + ' |')
    lines.extend(['','## Figures',''])
    for title, filename in plots:
        lines.extend([f'### {title}', '', f'![{title}](plots/{filename})', ''])
    lines.extend(['## Reproduction and scope','',
                  f"Verified {len(data['resources'])} training endpoints with {len(data['curves'])} full-model observations. "
                  "Each step consumes 65,536 training targets. Monitoring uses a separate 524,288 targets "
                  "every 400 updates, including step zero. Rank 0 receives the missing tensors for partial models. "
                  "The 1,000-update linear warmup is followed by constant 0.0004. Coverage and H never change within a run.",
                  '', 'Training transfer counts 2(k−1) copies of each FP32 tensor held on k workers. '
                  'NCCL operands count k copies. Physical traffic is unmeasured. '
                  'Evaluation work, memory and time have zero weight in all budget comparisons.', '',
                  'The [calibration record](protocol/'+scale+'-Q.json) binds the reference reports and five thresholds. '
                  'The [matrix](protocol/matrix.json) binds architecture, source, assignments and planned costs. '
                  'The [per-run evidence](runs/) includes session logs, checkpoint manifests and telemetry. '
                  '[TensorBoard events](tensorboard/) are published separately.', '',
                  'The numerical evidence includes [curves](curves.csv), [endpoints versus H400](endpoints.csv), '
                  '[all crossings](to_q.csv), [all reference pairs at Q](at_q.csv), '
                  '[single-observation loss matches](anchors.csv), [budget use](budgets.csv), '
                  '[best available and restricted losses](frontiers.csv) and [shared spending ranges](pairs.csv). '
                  'In the pair table the loss difference is right minus left. [Evaluation diagnostics](diagnostics.csv) '
                  'and [resource measurements](resources.csv) stay separate.', '',
                  'From the repository root run the following offline verification.', '',
                  '```sh',f'python -m osp_gpu.extended.report --scale {scale} --verify','```',''])
    return '\n'.join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory', type=Path, default=Path('osp_gpu/reports/stress_e'))
    p.add_argument('--scale', choices=('150M','400M'), required=True)
    opts = p.add_mutually_exclusive_group()
    opts.add_argument('--tables-only', action='store_true')
    opts.add_argument('--verify', action='store_true')
    args = p.parse_args()
    base = args.directory.resolve()/args.scale
    profiles, curves, frozen, rules, data = load(base, args.scale)
    tables(base, data, args.verify)
    if not args.tables_only:
        if args.verify:
            figures = read(base/'figures.json')
            for title, filename, checksum in figures:
                require(file_hash(base/'plots'/filename)==checksum, f'changed figure {filename}')
            text = markdown(base, args.scale, data, [(t,n) for t,n,_ in figures])
            require((base/'README.md').read_text()==text, 'changed summary')
        else:
            from .plots import render
            files = render(base, args.scale, profiles, curves, frozen, rules, data)
            figures = [(t,n,file_hash(base/'plots'/n)) for t,n in files]
            (base/'figures.json').write_text(json.dumps(figures,indent=2)+'\n')
            (base/'README.md').write_text(markdown(base, args.scale, data, files))
    print(args.scale, len(curves), 'trajectories,', len(data['curves']), 'observations,',
          len(data['budgets']), 'budget rows,', len(data['anchors']), 'anchor comparisons')


if __name__=='__main__':
    main()

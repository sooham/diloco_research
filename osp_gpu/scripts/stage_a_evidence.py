"""Verify and publish the current Stage A checks and all eight short probes."""
import argparse
import csv
import json
from pathlib import Path
import shutil

from ..guard import locked
from ..stress.plan import generate, read
from ..stress.study import Study
from ..utils import file_hash, write
from .stage_b_evidence import copy_attempt
from .stress_report import verify_optimizer, verify_round_rates


def export(root, out):
    specs, matrix = generate(root, check=True)
    study = Study(root, specs, matrix)
    study.stage_a_check()
    checks = read(root / 'runs/fixture/checks.json')
    probes = read(study.gates / 'projections.json')
    out.mkdir(parents=True, exist_ok=True)
    for name in ('A.json', 'projections.json', 'data.json'):
        shutil.copyfile(study.gates / name, out / name)
    for name in ('clock.json', 'fixture.log', 'runs/fixture/checks.json', 'plans/matrix.json'):
        shutil.copyfile(root / name, out / Path(name).name)
    fixture = out / 'fixture'
    fixture.mkdir(exist_ok=True)
    copy_attempt(study, 'fixture', fixture)
    for name, result in checks.items():
        shutil.copyfile(root / 'plans' / (name + '.json'), fixture / (name + '.json'))
        if not result['state_unchanged']:
            raise ValueError(f'{name} changed training state')
        for suffix in ('end', 'mid') if result['restart_checked'] else ('end',):
            folder = study.runs / 'fixture' / (name + '-' + suffix)
            record = read(folder / 'complete.json')
            for path, meta in record['files'].items():
                if file_hash(folder / path) != meta['hash']:
                    raise ValueError(f'{folder / path} hash changed')
            shutil.copyfile(folder / 'complete.json', fixture / (folder.name + '-manifest.json'))
    rows = []
    for name, probe in matrix['probes'].items():
        report = study.report(name, specs[name], verify_files=True)
        verify_optimizer(name, specs[name]['training'], report['config'])
        with (study.runs / name / 'rounds.jsonl').open() as records:
            rows_for_probe = [json.loads(record) for record in records]
        if [row['step'] for row in rows_for_probe] != list(range(probe['H'], report['steps']+1, probe['H'])):
            raise ValueError(f'{name} missing round record')
        verify_round_rates(name, rows_for_probe)
        dest = out / 'runs' / name
        dest.mkdir(parents=True, exist_ok=True)
        copy_attempt(study, name, dest)
        for f in ('ledger.json', 'run.json', 'rounds.jsonl', 'report.json', 'session-1.log'):
            shutil.copyfile(study.runs / name / f, dest / f)
        shutil.copyfile(study.runs / name / report['checkpoint'] / 'complete.json', dest / 'checkpoint-manifest.json')
        metric = report['evaluations'][-1]
        row = dict(slot=name, steps=report['steps'], syncs=report['round'],
                   training_targets=report['training_targets'],
                   training_flops=report['estimated_training_flops'],
                   training_transfer_bytes=report['modeled_training_transfer_bytes'],
                   training_operands=report['communication']['nccl_training_operand_bytes'],
                   monitor_rank=metric.get('monitor_rank', 'replicas'),
                   missing_blocks=len(metric.get('monitor_missing_blocks', [])),
                   evaluation_count=len(report['evaluations']),
                   monitor_targets=sum(e['target_count'] for e in report['evaluations']),
                   monitor_payload_bytes=report['communication'].get('nccl_monitor_send_bytes', 0),
                   monitor_operands=report['communication'].get('nccl_monitor_operand_bytes', 0),
                   monitor_flops=sum(e['estimated_evaluation_flops'] for e in report['evaluations']),
                   highest_projection_seconds=max(x['seconds'] for x in probes[name]['projected'].values()))
        rows.append(row)
    summary = dict(checks=checks, probes=rows, projections=probes, gate=read(study.gates / 'A.json'))
    write(root / 'stage-a-summary.json', summary)
    write(out / 'stage-a-summary.json', summary)
    with (out / 'probes.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    text = ['# Phase A · Correctness and feasibility', '',
            'All four tiny configurations and eight probes passed on four RTX 5090 GPUs. '
            'The [research plan](../../RESEARCH_PLAN.md) ranks training budgets only. '
            'Seed 17 and these probe losses are excluded from target calibration.', '',
            '## Reconstruction checks', '',
            '| Fixture | Monitor loss | Independent loss | Absolute difference | Exact restart |',
            '|---|---:|---:|---:|---|']
    for k, x in sorted(checks.items()):
        text.append(f"| {k} | {x['loss']:.8f} | {x['independent_loss']:.8f} | "
                    f"{abs(x['loss'] - x['independent_loss']):.3g} | "
                    f"{'Passed' if x['restart_checked'] else '—'} |")
    text += ['', 'State hashes matched before and after monitoring. Full-coverage D50 and combined H50 '
             'had identical released state hashes and losses. Partial arms passed holder means, '
             'checkpoint agreement, missing-tensor routing and interrupted restart checks.', '',
             '## Short probes', '',
             'Training totals cover four synchronizations. The last column reports one evaluation '
             'and is excluded from training communication. Full replicas exchange no weights.', '',
             '| Probe | Targets trained | Training TFLOPs | Training GB | Blocks received by rank 0 | Evaluation MB per pass |',
             '|---|---:|---:|---:|---:|---:|']
    for r in rows:
        text.append(f"| [{r['slot']}](runs/{r['slot']}/) | {r['training_targets']:,} | "
                    f"{r['training_flops']/1e12:.3f} | {r['training_transfer_bytes']/1e9:.4f} | "
                    f"{r['missing_blocks']} | {r['monitor_payload_bytes']/r['evaluation_count']/1e6:.3f} |")
    text += ['', 'See [probes.csv](probes.csv), [fixture checks](checks.json) and [resource projections](projections.json). '
             'Each transfer counts one FP32 payload and two submitted operands. '
             'Physical link traffic is unmeasured. Time projections are feasibility checks only.']
    (out / 'README.md').write_text('\n'.join(text) + '\n')
    print('Stage A verified', len(checks), 'fixtures and', len(rows), 'probes')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('.stress'))
    p.add_argument('--destination', type=Path, required=True)
    args = p.parse_args()
    with locked(args.root):
        export(args.root.resolve(), args.destination.resolve())

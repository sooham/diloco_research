"""Verify one completed screening slot and copy the publishable logs to an evidence tree."""
import argparse
import csv
import json
import math
from pathlib import Path
import re
import shutil

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from ..guard import locked
from ..stress.analysis import curve
from ..stress.plan import generate, read
from ..stress.study import Study
from ..utils import file_hash
from .stress_report import verify_optimizer, verify_round_rates


def copy_attempt(study, slot, out):
    """Keep stable device labels without publishing physical identifiers."""
    attempt = read(study.attempt(slot))
    labels = {uid: f'GPU-{i}' for i, uid in enumerate(
        re.findall(r'GPU-[0-9a-f-]{36}', attempt['hardware']['devices']))}
    if len(labels) != 4:
        raise ValueError('expected four physical devices')
    for ext, filename in [('.json', 'attempt.json'), ('.jsonl', 'telemetry.jsonl')]:
        text = study.attempt(slot).with_suffix(ext).read_text()
        for uid, label in labels.items():
            text = text.replace(uid, label)
        (out / filename).write_text(text)


def copy_slot(root, slot, destination):
    specs, plan = generate(root, check=True)
    study = Study(root, specs, plan)
    report = study.report(slot, specs[slot], verify_files=True)
    run = study.runs / slot
    ledger = read(run / 'ledger.json')
    if len(ledger['sessions']) != 1 or ledger['seconds'] > specs[slot]['run']['seconds']:
        raise ValueError('unexpected session count or duration')
    events = Path(ledger['sessions'][0]['tensorboard_dir'])
    if read(events / 'run.json')['binding'] != report['binding']:
        raise ValueError('TensorBoard identity changed')
    tb = EventAccumulator(str(events), size_guidance={'scalars': 0}).Reload()
    points = tb.Scalars('FullModel/monitor_loss')
    observations = report['evaluations']
    if ([p.step for p in points] != [e['step'] for e in observations]
            or not all(math.isclose(p.value, e['loss'], rel_tol=1e-6) for p, e in zip(points, observations))):
        raise ValueError('TensorBoard monitor observations differ from report')
    expected = {
        'training_targets': lambda e: e['training_targets'],
        'estimated_training_TFLOPs': lambda e: e['estimated_training_flops'] / 1e12,
        'modeled_training_transfer_GiB': lambda e: e['modeled_training_transfer_bytes'] / 2**30,
        'NCCL_training_operand_GiB': lambda e: e['communication']['nccl_training_operand_bytes'] / 2**30,
        'sync_rounds': lambda e: e['step'] // report['config']['H'],
    }
    if {s for s in tb.Tags()['scalars'] if s.startswith('Budget/')} != {'Budget/'+s for s in expected}:
        raise ValueError('unexpected budget scope in TensorBoard')
    for tag, measure in expected.items():
        values = tb.Scalars('Budget/' + tag)
        if len(values) != len(observations) or not all(
                v.step == e['step'] and math.isclose(v.value, measure(e), rel_tol=1e-6)
                for v, e in zip(values, observations)):
            raise ValueError(f'TensorBoard training budget mismatch at {tag}')
    rounds = tb.Scalars('Run/round')
    if [int(p.value) for p in rounds] != list(range(1, report['round']+1)):
        raise ValueError('TensorBoard rounds incomplete')
    verify_optimizer(slot, specs[slot]['training'], report['config'])
    rates = tb.Scalars('Optimizer/learning_rate')
    with (run/'rounds.jsonl').open() as records:
        for row, point, rate in zip(map(json.loads, records), rounds, rates, strict=True):
            verify_round_rates(slot, [row])
            if (row['step'] != point.step or rate.step != row['step']
                    or not math.isclose(rate.value, row['summary']['lr'], rel_tol=1e-6)):
                raise ValueError('round log and TensorBoard learning rate disagree')

    out = destination / 'runs' / slot
    out.mkdir(exist_ok=True, parents=True)
    for file in ('report.json', 'run.json', 'ledger.json', 'rounds.jsonl', 'session-1.log'):
        shutil.copyfile(run / file, out / file)
    shutil.copyfile(run / report['checkpoint'] / 'complete.json', out / 'checkpoint-manifest.json')
    tbdir = destination / 'tensorboard' / slot
    tbdir.mkdir(exist_ok=True, parents=True)
    for file in events.glob('events.out.tfevents.*'):
        shutil.copyfile(file, tbdir / f'events.out.tfevents.{file.name.split(".")[3]}.{slot}')
    shutil.copyfile(events / 'run.json', tbdir / 'run.json')

    copy_attempt(study, slot, out)
    data = curve(report)
    with (out / 'monitor.csv').open('w', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=list(data[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(data)
    stage = slot[0]
    path = study.gates / f'{stage}-Q.json'
    published = destination / 'protocol' / path.name
    if slot == f'{stage}3':
        study.target(stage)
        shutil.copyfile(path, published)
    if slot not in study.screens(stage, calibration=True) and file_hash(path) != file_hash(published):
        raise ValueError('published calibration no longer matches')
    print(slot, 'verified', len(rounds), 'rounds and', len(points), 'observations. Final loss', data[-1]['loss'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('slot', choices=[f'B{i}' for i in range(1, 12)] + [f'C{i}' for i in range(1, 10)])
    parser.add_argument('--root', type=Path, default=Path('.stress'))
    parser.add_argument('--destination', type=Path, required=True)
    args = parser.parse_args()
    with locked(args.root):
        copy_slot(args.root.resolve(), args.slot, args.destination.resolve())

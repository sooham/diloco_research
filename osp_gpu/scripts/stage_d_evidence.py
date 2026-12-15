"""CPU-only verification and export of one completed confirmation or its D holdout.

Use --holdout to export the once-only holdout result. Neither mode launches a job.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import re
import shutil

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from .. import final_evaluation
from ..guard import locked
from ..metrics import evaluation_flops, training_flops
from ..stress.analysis import curve, reconcile
from ..stress.plan import GPU, P, config_digest, generate, profile, read
from ..stress.study import Study
from ..tensorboard_compare import comparison_metrics
from ..utils import file_hash
from .stage_b_evidence import copy_attempt
from .stress_report import read_observations, require, verify_optimizer, verify_round_rates


def selected_jobs(root, slot):
    """Validate source, study gates, both Q values, selected arms and permutations."""
    specs, plan = generate(root, check=True)
    controller = Study(root, specs, plan)
    controller.prepared()
    controller.stage_a_check()
    choices, jobs = controller.selections()
    order = [name for stage in P['models'] for name in choices[stage]['order']]
    require(slot in jobs and order == list(jobs), f'{slot} is not in the frozen D order')
    return controller, jobs


def verify_logging(slot, spec, report, run, events):
    """Match the native writer to the frozen run, including all rates and budgets."""
    cfg = report['config']
    verify_optimizer(slot, spec['training'], cfg)
    require(read(events / 'run.json') == {'output': str(run.resolve()), 'binding': report['binding']},
            f'{slot} TensorBoard identity mismatch')
    tb = EventAccumulator(str(events), size_guidance={'scalars': 0}).Reload()
    expected = [(e['step'], comparison_metrics(cfg, e)) for e in report['evaluations']]
    budgets = {tag for tag in tb.Tags()['scalars'] if tag.startswith('Budget/')}
    require(budgets == {tag for tag in expected[0][1] if tag.startswith('Budget/')},
            f'{slot} incorrect TensorBoard budget scope')
    for tag in budgets | {'FullModel/monitor_loss', 'FullModel/monitor_perplexity', 'FullModel/evaluation_targets'}:
        for event, (step, metrics) in zip(tb.Scalars(tag), expected, strict=True):
            require(event.step == step and math.isclose(event.value, metrics[tag], rel_tol=1e-6),
                    f'{slot} TensorBoard mismatch at {step} for {tag}')
    steps = range(cfg['H'], report['steps'] + 1, cfg['H'])
    with (run / 'rounds.jsonl').open() as log:
        for step, row, number, rate in zip(steps, map(json.loads, log), tb.Scalars('Run/round'),
                                          tb.Scalars('Optimizer/learning_rate'), strict=True):
            verify_round_rates(slot, [row])
            require(step == row['step'] == number.step == rate.step
                    and row['round'] == number.value == step // cfg['H']
                    and math.isclose(rate.value, row['summary']['lr'], rel_tol=1e-6),
                    f'{slot} TensorBoard training log disagreement at {step}')


def _copy(source, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, dest)
    require(file_hash(dest) == file_hash(source), f'copy failed for {source}')


def copy_training_logs(slot, spec, report, run, events, destination):
    """Export one verified report with its actual endpoint and observation interval."""
    verify_logging(slot, spec, report, run, events)
    out = destination / 'runs' / slot
    for name in ('report.json', 'run.json', 'ledger.json', 'rounds.jsonl', 'session-1.log'):
        _copy(run / name, out / name)
    _copy(run / report['checkpoint'] / 'complete.json', out / 'checkpoint-manifest.json')
    tb = destination / 'tensorboard' / slot
    _copy(events / 'run.json', tb / 'run.json')
    files = list(events.glob('events.out.tfevents.*'))
    require(len(files) == 1, f'{slot} expected a single native writer')
    event = tb / f'events.out.tfevents.{files[0].name.split(".")[3]}.{slot}'
    _copy(files[0], event)
    require(list(tb.glob('events.out.tfevents.*')) == [event], f'{slot} extra event file in destination')
    interval = spec['run']['evaluation_interval']
    points = curve(report, interval)
    with (out / 'monitor.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(points[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(points)
    # The screening verifier expects a fixed endpoint. Substitute the observed
    # step count after the study controller has verified the stopping rule.
    cfg = report['config']
    costs = profile(cfg)
    costs.update(tokens=costs['tokens_per_step'] * report['steps'],
                 flops=training_flops(cfg, report['steps']))
    for _ in read_observations(destination, slot, report, costs, interval):
        pass
    print(slot, 'verified', report['round'], 'rounds and', len(points), 'observations',
          'at step', report['steps'], 'loss', points[-1]['loss'], flush=True)


def copy_protocol(controller, slot, destination, *, holdout=False):
    """Include the controls needed to rederive the slot identity offline."""
    out = destination / 'protocol'
    sources = [controller.root / 'plans/matrix.json', controller.root / 'confirmation' / (slot + '.json')]
    sources.extend(controller.gates / name for name in
                   ('A.json', 'data.json', 'B-Q.json', 'C-Q.json', 'selections.json'))
    if holdout:
        sources.append(controller.gates / 'holdouts.json')
    for source in sources:
        dest = out / source.name
        if dest.exists():
            require(file_hash(dest) == file_hash(source), f'published {source.name} changed')
        else:
            _copy(source, dest)


def _session(run, seconds):
    ledger = read(run / 'ledger.json')
    require(ledger['format'] == 4 and len(ledger['sessions']) == 1
            and ledger['sessions'][0]['status'] == 'complete'
            and 0 <= ledger['seconds'] <= seconds, f'{run.name} invalid session or duration')
    return ledger['sessions'][0]


def _device_ids(controller, key):
    devices = read(controller.gates / 'hardware.json')['devices']
    uuids = re.findall(r'GPU-[0-9a-f-]{36}', devices)
    raw = controller.attempt(key).with_suffix('.jsonl').read_text()
    require(len(set(uuids)) == 4 and set(re.findall(r'GPU-[0-9a-f-]{36}', raw, re.I)) == set(uuids),
            f'{key} telemetry hardware label mismatch')
    return uuids


def copy_slot(controller, slot, spec, destination):
    """Recheck actual stopping, counters, config and all checkpoint tensor hashes."""
    report = controller.report(slot, spec, verify_files=True)
    attempt = read(controller.attempt(slot))
    require(attempt['hardware'] == read(controller.gates / 'hardware.json')
            and attempt['config'] == config_digest(spec) and attempt['binding'] == report['binding']
            and attempt['steps'] == report['steps'] and 0 <= attempt['elapsed'] <= spec['run']['seconds']
            and attempt['reason'] == ('attained' if report['quality_target_attained'] else 'step_cap'),
            f'{slot} incorrect confirmation record')
    run = controller.runs / slot
    checkpoint = run / report['checkpoint']
    record = read(checkpoint / 'complete.json')
    snapshots = len(report['evaluations']) if report['config']['coverage'] < 1 else 0
    require(record['format'] == 4 and record['round'] == report['round']
            and record['snapshot_count'] == snapshots
            and all((checkpoint / k).stat().st_size == info['bytes'] for k, info in record['files'].items()),
            f'{slot} checkpoint metadata mismatch')
    events = Path(_session(run, spec['run']['seconds'])['tensorboard_dir'])
    require(events.resolve().is_relative_to(controller.root / 'tensorboard' / slot),
            f'{slot} writer path differs from slot')
    _device_ids(controller, slot)
    copy_protocol(controller, slot, destination)
    copy_training_logs(slot, spec, report, run, events, destination)
    copy_attempt(controller, slot, destination / 'runs' / slot)


def copy_holdout(controller, slot, spec, destination):
    """Verify the frozen one-shot gate and the settled holdout, without evaluating."""
    select_key, key = 'select-' + slot, 'holdout-' + slot
    require(controller.completed(select_key) and controller.completed(key),
            f'{slot} holdout is incomplete')
    controller.report(slot, spec)
    run = controller.runs / slot
    selection, _, cfg, _, checkpoint = final_evaluation.check_selection(run)
    require(selection['hash'] == read(controller.attempt(select_key))['selection']
            == read(controller.gates / 'holdouts.json')[slot]
            and selection['protocol_sha256'] == file_hash(GPU / 'STRESS.md'),
            f'{slot} holdout gate changed')
    loss = controller.holdout_loss(slot)
    source = run / 'holdout'
    attempt = source / 'attempt'
    _session(attempt, P['holdout_seconds'])
    report = read(attempt / 'report.json')
    metrics = report['metrics']
    # Holdout uses one separate full-model socket snapshot and no NCCL updates.
    reconcile(cfg, report['communication'], 0, 0)
    job = {'selection_hash': selection['hash'], 'run': selection['run']}
    require(read(attempt / 'run.json') == read(attempt / 'ledger.json')['spec'] == job
            and report['selection'] == selection and not report['communication_is_lower_bound']
            and report['communication']['payload_by_category']['snapshot_evaluation'] == 4 * cfg['P']
            and math.isfinite(loss) and math.isclose(metrics['perplexity'], math.exp(loss), rel_tol=1e-6)
            and metrics['step'] == checkpoint['step'] and metrics['target_unit'] == 'token'
            and metrics['estimated_evaluation_flops'] == evaluation_flops(cfg, metrics['target_count']),
            f'{slot} inconsistent holdout report')
    out = destination / 'holdout' / slot
    copy_protocol(controller, slot, destination, holdout=True)
    for name in ('selection.json', 'protocol.txt'):
        _copy(source / name, out / name)
    for name in ('report.json', 'ledger.json', 'run.json', 'session-1.log'):
        _copy(attempt / name, out / 'attempt' / name)
    _copy(controller.attempt(select_key), out / 'select-attempt.json')
    _copy(controller.attempt(key), out / 'attempt/attempt.json')
    # Holdout allocations record no hardware field. Use the same stable IDs
    # as training via the hardware gate checked at the holdout launch.
    telemetry = controller.attempt(key).with_suffix('.jsonl').read_text()
    for i, uid in enumerate(_device_ids(controller, key)):
        telemetry = telemetry.replace(uid, f'GPU-{i}')
    (out / 'attempt/telemetry.jsonl').write_text(telemetry)
    print(slot, 'verified holdout loss', loss, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('slot')
    parser.add_argument('--root', type=Path, default=Path('.stress'))
    parser.add_argument('--destination', type=Path, required=True)
    parser.add_argument('--holdout', action='store_true', help='export the completed D holdout only')
    args = parser.parse_args()
    root = args.root.resolve()
    with locked(root):
        controller, jobs = selected_jobs(root, args.slot)
        if args.holdout:
            require(set(read(controller.gates / 'holdouts.json')) == set(jobs), 'incomplete holdout gate')
        export = copy_holdout if args.holdout else copy_slot
        export(controller, args.slot, jobs[args.slot], args.destination.resolve())


if __name__ == '__main__':
    main()

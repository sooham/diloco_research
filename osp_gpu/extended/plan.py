"""Expand the separate Stage E design without changing the frozen A–D study."""
import json
from copy import deepcopy
from pathlib import Path
from statistics import mean, median

from ..metrics import training_flops
from ..run import resolve
from ..stress.plan import GPU, P, build, config_digest, digest, freeze, profile, read, sources
from ..utils import file_hash

HERE = Path(__file__).resolve().parent
E = read(HERE / 'protocol.json')


def names(scale):
    if scale not in E['scales']:
        raise ValueError('unexpected architecture')
    return [f'E-{scale}-{i:02}' for i in range(1, 13)]


def parent(scale, index):
    """H400 inherits H200's assignment, local optimizer and monitored shape."""
    prefix = {'150M': 'B', '400M': 'C'}[scale]
    coverage, h = divmod(index, 4)
    return prefix + str(1 + coverage * 3 + min(h, 2))


def identities():
    hashes = sources()
    # The published design extends the plan text. The A–D freeze retains its own
    # original plan hash. The E protocol records the immutable published revision.
    del hashes['RESEARCH_PLAN.md']
    for name in ('extended/protocol.json', 'extended/plan.py', 'extended/runner.py',
                 'scripts/stage_d_evidence.py', 'scripts/stage_b_evidence.py', 'scripts/stress_report.py'):
        hashes[name] = file_hash(GPU / name)
    return hashes


def matrix(root, scale, templates=None):
    if templates is None:
        templates = build(root)[0]
    specs, rows = {}, {}
    protocol = deepcopy(E)
    protocol.update(models={'E': dict(scale=scale, microbatch=P['models'][parent(scale, 0)[0]]['microbatch'])},
                    sequences_per_gpu=P['sequences_per_gpu'],
                    training=P['training'])
    updates = E['steps']
    for i, slot in enumerate(names(scale)):
        base = parent(scale, i)
        cfg = deepcopy(templates[base])
        interval = E['intervals'][i % 4]
        cfg['experiment']['arm'] = ('D' if i < 4 else 'C') + str(interval)
        cfg['data_root'] = str(root / 'c4')
        cfg['dataset']['splits']['train']['files'] = [
            f'en/c4-train.{k:05d}-of-01024.json.gz' for k in E['train_shards']]
        cfg['run'].update(steps=updates, evaluation_interval=E['evaluation']['interval'],
                          checkpoint_interval=updates, seconds=E['seconds'])
        spec, settings, _ = resolve(cfg)
        costs = profile(settings)
        n = updates // interval
        if (settings['coverage'] != E['coverages_percent'][i//4]/100 or settings['H'] != interval
                or settings['seed'] != E['screen_seed'] or settings['compute_schedule'] is not None
                or settings['lr_schedule']['type'] != 'constant' or settings['lr_schedule']['warmup_steps'] != 1000
                or settings['lr'] != .0004 or settings['checkpoint_layout'] != 'weights'
                or not settings['parallel_monitor'] or spec['run']['quality_target'] is not None
                or spec['run']['allow_data_reuse'] or costs['tokens_per_step'] != 65536):
            raise ValueError(f'invalid Stage E settings for {slot}')
        specs[slot] = spec
        rows[slot] = dict(costs, scale=scale, steps=updates, rounds=n, seconds=E['seconds'],
                          parent=base, tokens=updates*costs['tokens_per_step'], flops=training_flops(settings, updates),
                          training_bytes=n*costs['modeled_per_sync'], training_operands=n*costs['operands_per_sync'])
    return specs, dict(protocol=protocol, sources=identities(), screens=rows,
                       configs={k: config_digest(v) for k, v in specs.items()})


def generate(root, *, check=True):
    templates = build(root)[0]
    specs, matrices = {}, {}
    for scale in E['scales']:
        jobs, plan = matrix(root, scale, templates)
        specs.update(jobs)
        matrices[scale] = plan
        folder = root / 'plans' / scale
        for filename, value in {**jobs, 'matrix': plan}.items():
            path = folder / f'{filename}.json'
            if not check:
                freeze(path, value)
            if file_hash(path) != config_digest(value):
                raise ValueError(f'changed stage E metadata {filename}')
    if len({digest(s['dataset']) for s in specs.values()}) != 1 or len(specs) != 24:
        raise ValueError('expected one common corpus and exactly 24 jobs')
    return specs, matrices


def calibration(scale, references, hashes):
    """Use the four complete full-model reference curves from this scale only."""
    ids = names(scale)[:4]
    if set(references) != set(ids) or set(hashes) != set(ids):
        raise ValueError('all four full-model references are required')
    losses, thresholds = {}, {}
    for key, step in E['calibration']['steps'].items():
        row = {}
        for slot in ids:
            (loss,) = [e['loss'] for e in references[slot] if e['step'] == step]
            row[slot] = loss
        losses[key] = row
        thresholds[key] = median(row.values()) + E['calibration']['offset']
    return dict(targets=thresholds, losses=losses, reports=hashes)


def projection(previous, matrices):
    """Preserve startup/save cost once. Extrapolate local compute, sync and monitoring separately."""
    forecasts = {}
    for plan in matrices.values():
        for slot, p in plan['screens'].items():
            arm = p['parent']
            folder = previous / 'runs' / arm
            attempt = read(previous / 'attempts' / (arm + '.json'))
            report = read(folder / 'report.json')
            if (attempt['status'] != 'complete' or attempt['report'] != file_hash(folder / 'report.json')
                    or attempt['rounds'] != file_hash(folder / 'rounds.jsonl')):
                raise ValueError(f'{arm} screening records changed')
            with (folder / 'rounds.jsonl').open() as f:
                rounds = list(map(json.loads, f))
            grid = report['evaluations']
            local = mean(r['round_wall_seconds']-r['synchronization_seconds'] for r in rounds[1:]) / report['config']['H']
            sync = mean(r['synchronization_seconds'] for r in rounds[1:])
            monitor = mean(b['elapsed_run_seconds']-a['elapsed_run_seconds'] -
                           sum(r['round_wall_seconds'] for r in rounds if a['step'] < r['step'] <= b['step'])
                           for a, b in zip(grid, grid[1:]))
            seconds = (attempt['elapsed'] + (p['steps']-report['steps'])*local
                       + (p['rounds']-len(rounds))*sync + (26-len(grid))*max(0, monitor))
            forecasts[slot] = dict(screen=arm, seconds=seconds, local_step_seconds=local, sync_seconds=sync,
                                   monitor_seconds=monitor, checkpoint_bytes=p['checkpoint_estimate'],
                                   recovered_supervision=bool(attempt.get('supervision_recovery')))
    return dict(runs=forecasts, training_seconds=sum(x['seconds'] for x in forecasts.values()),
                checkpoint_bytes=sum(x['checkpoint_bytes'] for x in forecasts.values()), allocation_seconds=E['seconds'])

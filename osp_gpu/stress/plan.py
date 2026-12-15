"""Offline expansion of the fixed matrix using the project's config resolver."""
import json
import random
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

from ..comparison import specifications, subnetwork_assignment
from ..metrics import evaluation_flops, training_flops, training_flops_per_step, training_transfer_bytes
from ..run import resolve
from ..utils import canonical, file_hash

GPU = Path(__file__).resolve().parents[1]
CONFIG = GPU / 'configs/stress/protocol.json'


def read(path):
    return json.loads(path.read_text())


P = read(CONFIG)


def digest(value):
    return sha256(canonical(value)).hexdigest()


def formatted(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()


def config_digest(spec):
    return sha256(formatted(spec)).hexdigest()


def freeze(path, value):
    """Idempotent under the study lock, never replace a prior choice."""
    if path.exists():
        if read(path) != value:
            raise ValueError(f'{path} differs from the frozen record')
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix('.json.tmp')
        temporary.write_bytes(formatted(value))
        temporary.replace(path)


def sources():
    files = [*GPU.glob('*.py'), *GPU.glob('stress/*.py'), GPU / 'diloco.json',
             GPU / 'requirements.blackwell.lock', GPU / 'configs/preliminary_r_c4.json',
             CONFIG, GPU / 'STRESS.md', GPU / 'RESEARCH_PLAN.md']
    return {str(f.relative_to(GPU)): file_hash(f) for f in sorted(files)}


def training_targets(cfg, steps):
    return steps * cfg['num_workers'] * cfg['batch_size'] * cfg['model']['block_size']


def profile(cfg):
    masks = [[int(i in h) for h in cfg['block_holders']] for i in range(4)]
    matrix = [[sum(a*b for a, b in zip(x, y)) for y in masks] for x in masks]
    replicas = int(4 * cfg['coverage'])
    for i, row in enumerate(matrix):
        for j, count in enumerate(row):
            if count != (3 * replicas if i == j else replicas * (replicas-1)):
                raise ValueError('unexpected pairwise overlap')
    # R/O also reduce one FP64 squared-norm scalar on all four ranks.
    training = training_transfer_bytes(cfg, cfg['H'])
    # Only the designated evaluator acquires missing tensors. Each FP32 transfer
    # has one payload, and two submitted operands (sender and receiver).
    monitor = 4 * (cfg['P'] - cfg['P_i'][P['evaluation']['partial_model_rank']])
    if (cfg['nccl_monitor_operand_bytes_per_evaluation'] != 2 * monitor
            or cfg['nccl_monitor_payload_bytes_per_evaluation'] != monitor):
        raise ValueError('reconstruction counters differ from missing rank-0 parameters')
    targets = cfg['evaluation_segments'] * cfg['model']['block_size']
    return dict(arm=cfg['arm'], H=cfg['H'], coverage=cfg['coverage'], P=cfg['P'], P_i=cfg['P_i'],
                masks=masks, overlap=matrix, flops_per_step=training_flops_per_step(cfg),
                flops_per_round=training_flops(cfg, cfg['H']),
                tokens_per_step=training_targets(cfg, 1),
                operands_per_sync=cfg['nccl_training_operand_bytes_per_round'],
                operands_per_monitor=cfg['nccl_monitor_operand_bytes_per_evaluation'],
                modeled_per_sync=training, modeled_per_monitor=monitor,
                evaluation_tokens_per_monitor=targets, evaluation_flops_per_monitor=evaluation_flops(cfg, targets),
                checkpoint_estimate=4 * cfg['P'],
                restart_estimate=8 * (cfg['P'] + sum(cfg['P_i'])))


def build(root):
    """The D slots name eligible parent specs. Only selection can bind Q and the winner."""
    data = root / 'c4'
    specs, rows, probes, orders = {}, {}, {}, {}
    fixture = P['stage_a']
    ev = P['evaluation']
    for stage, model in P['models'].items():
        base = specifications('screening', 2400, model['seconds'], data, seed=P['screen_seed'],
                              model_scale=model['scale'], workers=4, sync_interval=100)
        reference = training_flops_per_step(resolve(base['D100'] | {
            'training': dict(base['D100']['training'], batch_size=P['sequences_per_gpu'])})[1])

        def make(arm, coverage, steps, *, probe=False, tiny=False):
            template = arm if arm in ('R', 'O') else arm[0] + '100'
            spec = deepcopy(base[template])
            files = [f'en/c4-train.{i:05d}-of-01024.json.gz' for i in P['train_shards']]
            spec['dataset']['splits']['train'].update(files=files, max_bytes=None)
            spec['experiment'].update(arm=arm, assignment=subnetwork_assignment(12, 4, coverage / 100))
            spec['training'].update(batch_size=P['sequences_per_gpu'], microbatch_size=model['microbatch'])
            spec['execution'].update(evaluation_segments=ev['segments'], evaluation_batch_size=ev['microbatch'],
                                     research_metrics=True, checkpoint_layout='shared' if tiny else 'weights')
            if arm == 'R':
                spec['execution'].update(compile_ddp=True, fused_ce=True, ddp_monitor=True)
            else:
                spec['execution'].update(compile_local=not tiny, parallel_monitor=True)
            spec['run'].update(steps=steps, evaluation_interval=steps if probe or tiny else ev['interval'],
                               checkpoint_interval=steps, rss_bytes=P['rss_bytes'])
            if probe or tiny:
                spec['training']['seed'] = fixture['seed']
                spec['run']['seconds'] = fixture['fixture_seconds' if tiny else 'probe_seconds']
            if tiny:
                spec['model'].update(n_embd=64, n_head=1, head_dim=64, block_size=64)
                spec['training'].update(batch_size=1, microbatch_size=1)
                spec['execution'].update(evaluation_segments=16, evaluation_batch_size=2)
            _, cfg, _ = resolve(spec)
            cost = training_flops_per_step(cfg)
            spec['training']['compute_schedule'] = {'budget': 88000 * (cost if tiny else reference),
                                                     'per_step': cost}
            return resolve(spec)[:2]

        if stage == 'B':
            for arm, coverage, steps in [('C4', 50, 8), ('C4', 75, 8), ('D50', 100, 50), ('C50', 100, 50)]:
                specs[f'A-tiny-{coverage}-{arm}'] = make(arm, coverage, steps, tiny=True)[0]
        arms = [(('D' if p == 100 else 'C') + str(h), p)
                for p in P['coverages_percent'] for h in P['intervals']]
        arms += [(a, 100 if a == 'R' else 50) for a in model['controls']]
        for n, (arm, p) in enumerate(arms, 1):
            name = f'{stage}{n}'
            steps = 2400 if arm in ('R', 'O') else model['steps'][str(p)]
            specs[name], cfg = make(arm, p, steps)
            costs = profile(cfg)
            rounds = steps // cfg['H']
            rows[name] = dict(costs, scale=model['scale'], steps=steps, rounds=rounds,
                              seconds=model['seconds'], tokens=training_targets(cfg, steps),
                              flops=training_flops(cfg, steps),
                              training_bytes=rounds * costs['modeled_per_sync'],
                              training_operands=rounds * costs['operands_per_sync'])
            h = 1 if arm in ('R', 'O') else fixture['probe_interval']
            probe_arm = arm if h == 1 else arm[0] + str(h)
            key = f"A-{model['scale']}-{probe_arm}-p{p}"
            if key not in probes:
                specs[key], probe_cfg = make(probe_arm, p, fixture['probe_rounds'] * h, probe=True)
                probes[key] = dict(profile(probe_cfg), predicts=[])
            probes[key]['predicts'].append(name)
        for seed in P['confirmation_seeds']:
            order = [f'{stage}{i}' for i in (1, 2, 3)] + ['selected']
            random.Random(f"{P['permutation_seed']}/{stage}/{seed}").shuffle(order)
            orders[f'{stage}-{seed}'] = order

    a = sum(p['checkpoint_estimate'] for p in probes.values())
    screening = sum(p['checkpoint_estimate'] for p in rows.values())
    confirmation = sum(3 * sum(rows[f'{stage}{i}']['restart_estimate'] for i in (1, 2, 3, 4))
                       for stage in P['models'])
    budget = {key: minutes * 60 for key, minutes in P['minutes'].items()}
    if (sum(budget.values()) != 81540 or len(rows) != 20 or len(orders) != 6
            or fixture['fixture_seconds'] + len(probes)*fixture['probe_seconds'] > budget['a']
            or P['holdout_seconds'] * 24 != budget['holdout']):
        raise ValueError('study matrix or allocation changed')
    for stage, model in P['models'].items():
        if (sum(v['seconds'] for k, v in rows.items() if k.startswith(stage)) != budget[stage.lower()]
                or 12 * model['seconds'] != budget['d-' + model['scale'][:-1]]):
            raise ValueError('stage allocation mismatch')
    slots = []
    for pair, order in orders.items():
        stage, seed = pair.split('-')
        for parent in order:
            slots.append(dict(stage=stage, seed=int(seed), parent=parent, scale=P['models'][stage]['scale'],
                              target=f'gates/{stage}-Q.json', selection='gates/selections.json',
                              seconds=P['models'][stage]['seconds'], holdout_seconds=P['holdout_seconds']))
    manifest = dict(protocol=P, sources=sources(), screens=rows, probes=probes, order=orders,
                    confirmation_slots=slots,
                    checkpoint_bytes=dict(a=a, screening=screening, confirmation_max=confirmation),
                    configs={name: config_digest(spec) for name, spec in specs.items()})
    return specs, manifest


def generate(root, *, check=False):
    specs, plan = build(root)
    folder = root / 'plans'
    for name, spec in specs.items():
        path = folder / f'{name}.json'
        if not check:
            freeze(path, spec)
        if file_hash(path) != plan['configs'][name]:
            raise ValueError(f'config changed: {path}')
    if not check:
        freeze(folder / 'matrix.json', plan)
        freeze(folder / 'confirmation-slots.json', plan['confirmation_slots'])
    if read(folder / 'confirmation-slots.json') != plan['confirmation_slots']:
        raise ValueError('prospective order changed')
    if read(folder / 'matrix.json') != plan:
        raise ValueError('plan or source changed, preserve the existing study and use a fresh root')
    return specs, plan


def confirmation(specs, plan, stage, winner, q):
    if winner is None:
        return {}
    if winner not in [stage + str(i) for i in range(4, 10)]:
        raise ValueError('invalid selection')
    result = {}
    for seed in P['confirmation_seeds']:
        for slot in plan['order'][f'{stage}-{seed}']:
            parent = winner if slot == 'selected' else slot
            spec = deepcopy(specs[parent])
            spec['training']['seed'] = seed
            spec['run']['quality_target'] = q
            spec['execution']['checkpoint_layout'] = 'shared'
            result[f'D-{stage}-{seed}-{parent}'] = resolve(spec)[0]
    return result

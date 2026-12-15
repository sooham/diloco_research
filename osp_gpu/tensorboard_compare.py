"""Shared TensorBoard charts and a replay of recorded comparisons.

The exporter writes a fresh event tree. It never loads a checkpoint or evaluates
a model. All x coordinates are completed optimizer steps per worker.
"""
import argparse
import json
from pathlib import Path

from .metrics import training_flops, training_flops_per_step, training_transfer_bytes


def targets_per_step(cfg):
    length = cfg['model']['block_size'] if cfg['kind'] == 'lm' else 1
    return cfg['num_workers'] * cfg['batch_size'] * length


def training_scope(cfg):
    return 'subnetwork' if any(p < cfg['P'] for p in cfg['P_i']) else 'full_replica'


class Window:
    """Combine complete rounds on the common evaluation grid, using bounded state."""

    def __init__(self, cfg, interval):
        self.cfg = cfg
        self.interval = interval
        self.reset()

    def reset(self):
        self.sums = {name: 0.0 for name in self.cfg['workers']}
        self.steps = 0
        self.seconds = 0.0

    def add(self, step, workers, seconds=None):
        h = self.cfg['H']
        if (step - h) % self.interval != self.steps:
            # A resume inside a window cannot reconstruct its missing prefix.
            self.reset()
            if (step - h) % self.interval:
                return {}
        for name in self.sums:
            loss = workers[name]['losses']
            if loss['count'] != h:
                raise ValueError('unexpected worker loss count')
            self.sums[name] += loss['mean'] * h
        self.steps += h
        if self.seconds is not None:
            self.seconds = None if seconds is None else self.seconds + seconds
        if self.steps != self.interval:
            return {}
        # Each worker processes the same number of targets at each update.
        means = {name: total / self.steps for name, total in self.sums.items()}
        scope = training_scope(self.cfg)
        suffix = f'{self.steps}_steps'
        values = {
            f'Training/{scope}_loss_mean_{suffix}': sum(means.values()) / len(means),
            f'Training/{scope}_worker_loss_range_{suffix}': max(means.values()) - min(means.values()),
            **{f'Workers/{scope}_loss_mean_{suffix}/{name}': mean for name, mean in means.items()},
        }
        if self.seconds and self.seconds > 0:
            values[f'Performance/seconds_per_step_{suffix}'] = self.seconds / self.steps
            values[f'Performance/targets_per_second_{suffix}'] = (
                targets_per_step(self.cfg) * self.steps / self.seconds)
        self.reset()
        return values


def comparison_metrics(cfg, value):
    """Compare quality at training-only budgets. All non-training costs are diagnostics."""
    step = value['step']
    split = value['split']
    metrics = {
        f'FullModel/{split}_loss': value['loss'],
        'FullModel/evaluation_targets': value['target_count'],
        'Budget/training_targets': step * targets_per_step(cfg),
        'Budget/sync_rounds': step // cfg['H'],
        'Budget/modeled_training_transfer_GiB': training_transfer_bytes(cfg, step) / 2**30,
    }
    flops = value.get('estimated_training_flops')
    if flops is None:
        flops = training_flops(cfg, step)
    metrics['Budget/estimated_training_TFLOPs'] = flops / 1e12
    if value.get('perplexity') is not None:
        metrics[f'FullModel/{split}_perplexity'] = value['perplexity']
    comm = value.get('communication', {})
    if cfg['transport'] == 'nccl' and 'nccl_collective_operand_bytes' in comm:
        total = comm['nccl_collective_operand_bytes']
        monitor = comm.get('nccl_monitor_operand_bytes', 0)
        metrics['Diagnostics/NCCL_all_operand_GiB'] = total / 2**30
        metrics['Budget/NCCL_training_operand_GiB'] = (total - monitor) / 2**30
        metrics['Diagnostics/NCCL_monitor_operand_GiB'] = monitor / 2**30
        if 'nccl_monitor_send_bytes' in comm:
            metrics['Diagnostics/monitor_transfer_GiB'] = comm['nccl_monitor_send_bytes'] / 2**30
    if 'socket_application_bytes' in comm:
        metrics['Diagnostics/socket_application_MiB'] = comm['socket_application_bytes'] / 2**20
    snapshot = comm.get('by_category', {}).get('snapshot_evaluation')
    if snapshot is not None:
        metrics['Diagnostics/socket_snapshot_subset_MiB'] = snapshot / 2**20
    return metrics


def run_guide(cfg, interval):
    blocks = [
        [i for i, holders in enumerate(cfg['block_holders']) if rank in holders]
        for rank in range(cfg['num_workers'])]
    return (
        f"**{cfg['arm']}** · H = {cfg['H']} · {targets_per_step(cfg):,} training targets/step · "
        f"seed {cfg['seed']} · microbatch {cfg['microbatch_size']} · "
        f"{cfg['P']:,} full parameters · {cfg['P_shared']:,} held by all workers\n\n"
        "Use **Step** with smoothing 0. FullModel evaluates the assembled model after synchronization "
        "(step 0 is initialization). Budget covers training only. Diagnostics includes reconstruction, "
        "all NCCL operands and socket traffic. Physical link traffic is unmeasured.\n\n"
        f"Training uses {interval}-step means of local pre-update losses. "
        f"Worker scope: **{training_scope(cfg)}**. Worker loss differences also reflect different batches.\n\n"
        "Worker | Blocks | Parameters\n--- | --- | ---\n" +
        '\n'.join(f'{name} | {blocks[i]} | {cfg["P_i"][i]:,}' for i, name in enumerate(cfg['workers'])))


def add_ddp_comparison(series, reference, split):
    """Signed full-model loss gap and tensor-volume ratio at equal exposure."""
    loss = f'FullModel/{split}_loss'
    for rows in series:
        for step, row in rows.items():
            base = reference[step]
            row[f'VsDDP/{split}_loss_minus_DDP'] = row[loss] - base[loss]
            for key in ('NCCL_training_operand', 'modeled_training_transfer'):
                tag = f'Budget/{key}_GiB'
                if base.get(tag, 0) > 0 and tag in row:
                    row[f'VsDDP/{key}_fraction'] = row[tag] / base[tag]


def export(paths, output, through_step):
    """Replay only matched observations. Leave the original ledgers and events intact."""
    from .tensorboard_logging import method_name, writer_type

    if len(paths) < 2:
        raise ValueError('select at least two runs')
    reports = [json.loads((path / 'report.json').read_text()) for path in paths]
    configs = [r['config'] for r in reports]
    labels = [method_name(c) for c in configs]
    if any(c.get('research_metrics') for c in configs):
        labels = [f"{label}-p{c['coverage']:.0%}" if c['family'] == 'C' else label
                  for label, c in zip(labels, configs)]
    if len(set(labels)) != len(labels):
        raise ValueError('select one run per method')
    keys = ('model', 'data_hash', 'seed', 'num_workers', 'batch_size', 'microbatch_size', 'evaluation_batch_size',
            'shuffle_block_segments', 'evaluation_segments', 'precision', 'attention_backend',
            'optimizer', 'lr', 'lr_schedule', 'compute_schedule', 'grad_clip_norm', 'transport')
    for key in keys:
        if key == 'compute_schedule' and all(c.get('research_metrics') for c in configs):
            # The screening schedule is normalized to a common amount of training compute.
            schedules = [c.get(key) for c in configs]
            if (all(schedules) and len({s['budget'] for s in schedules}) == 1
                    and all(s['per_step'] == training_flops_per_step(c) for s, c in zip(schedules, configs))):
                continue
        if any(c.get(key) != configs[0].get(key) for c in configs[1:]):
            raise ValueError(f'incompatible runs: {key}')
    if len({bool(c.get('parallel_monitor') or c.get('ddp_monitor')) for c in configs}) != 1:
        raise ValueError('incompatible runs: monitor transport')
    intervals = [json.loads((p / 'run.json').read_text())['run']['evaluation_interval'] for p in paths]
    interval = intervals[0]
    if (len(set(intervals)) != 1 or through_step <= 0 or through_step % interval
            or any(interval % c['H'] for c in configs)):
        raise ValueError('use the same evaluation interval and a complete window endpoint')
    grid = list(range(0, through_step + 1, interval))
    series = []
    evaluation_sets = set()
    for path, report, cfg in zip(paths, reports, configs):
        if report['status'] not in ('running', 'paused', 'complete') or report.get('communication_is_lower_bound'):
            raise ValueError(f'cannot compare incomplete accounting in {path}')
        points = [e for e in report['evaluations'] if e['step'] <= through_step]
        if [e['step'] for e in points] != grid or any('communication' not in e for e in points):
            raise ValueError(f'missing evaluation or counters in {path}')
        evaluation_sets.update((e['split'], e['target_count'], e.get('target_unit')) for e in points)
        if len(evaluation_sets) != 1:
            raise ValueError('different evaluation splits or target counts')
        window = Window(cfg, interval)
        rows = {e['step']: comparison_metrics(cfg, e) for e in points}
        with (path / 'rounds.jsonl').open() as log:
            for step in range(cfg['H'], through_step + 1, cfg['H']):
                record = json.loads(next(log, 'null'))
                if not record or record['step'] != step or record['round'] != step // cfg['H']:
                    raise ValueError(f'missing or unordered round at step {step} in {path}')
                values = window.add(step, record['workers'], record.get('round_wall_seconds'))
                if values:
                    rows[step].update(values)
        series.append(rows)
    guide = ''
    if 'DDP' in labels:
        add_ddp_comparison(series, series[labels.index('DDP')], reports[0]['evaluations'][0]['split'])
        guide = ('\n\nVsDDP compares equal training targets. Negative loss gaps favor the selected method. '
                 'A training operand fraction of 0.02 means 2% of DDP training tensor volume at that step. '
                 'This does not establish savings at equal quality.')
    writer = writer_type()
    output.mkdir(parents=True, exist_ok=False)
    different_sources = any(c['runtime_source'] != configs[0]['runtime_source'] for c in configs[1:])
    warning = 'Source or runtime versions differ. Treat this as exploratory.' if different_sources else ''
    if warning:
        print(warning)
    for path, label, report, rows in zip(paths, labels, reports, series):
        with writer(log_dir=str(output / label)) as events:
            events.add_text('Run/guide', run_guide(report['config'], interval) + guide +
                            f'\n\nStatic replay through step {through_step}. Use Step only. {warning}'
                            f'\n\nSource: `{path}` · binding `{report["binding"]}`', 0)
            for step, values in rows.items():
                for tag, value in values.items():
                    events.add_scalar(tag, value, step)
    print(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--through-step', type=int, required=True)
    parser.add_argument('runs', nargs='+', type=Path)
    args = parser.parse_args()
    export(args.runs, args.output, args.through_step)

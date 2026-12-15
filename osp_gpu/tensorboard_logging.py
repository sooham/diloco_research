"""Optional TensorBoard mirror of coordinator metrics. Workers never open writers."""
import json
from pathlib import Path
import sys

from .optim import schedule
from .tensorboard_compare import Window, comparison_metrics, run_guide, targets_per_step, training_scope
from .utils import write


def writer_type():
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError as exc:
        raise RuntimeError('TensorBoard logging requires python -m pip install tensorboard '
                           'in the training environment') from exc
    return SummaryWriter


def method_name(cfg):
    family = cfg['family']
    if family == 'R':
        return 'DDP' if cfg['gradient_backend'] == 'ddp' else 'R-manual'
    if family == 'O':
        return 'SDP'
    method = {'D': 'DiLoCo', 'C': 'DiLoCo-SDP', 'A': 'Average-SDP'}[family]
    return f"{method}-H{cfg['H']}"


def event_directory(root, cfg, binding, base, sessions, *, name=None):
    """Claim one run directory atomically, even for parallel sweeps with identical arms."""
    if base is not None:
        base = Path(base).expanduser().resolve()
    previous = next((s['tensorboard_dir'] for s in reversed(sessions) if 'tensorboard_dir' in s), None)
    identity = {'output': str(root), 'binding': binding}
    if previous:
        path = Path(previous)
        if base is not None and path.parent.parent != base:
            raise ValueError('resume must use the original TensorBoard root')
        if json.loads((path / 'run.json').read_text()) != identity:
            raise ValueError('TensorBoard run identity changed')
        return path

    if base is None:
        runs = root.parent.parent
        base = runs.with_name('osp-tensorboard') if runs.name == 'osp-runs' else Path('osp-tensorboard')
    group = (base / root.parent.name).resolve()
    if group == root or root in group.parents:
        raise ValueError('keep the TensorBoard root outside the run output')
    group.mkdir(parents=True, exist_ok=True)
    name = name or method_name(cfg)
    path = group / name
    index = 1
    while True:
        try:
            path.mkdir()
            break
        except FileExistsError:
            index += 1
            path = group / f'{name}-{binding[:10]}-{index}'
    write(path / 'run.json', identity)
    return path


class TensorBoard:
    """One coordinator writer. A dashboard I/O error must not cost a training attempt."""

    def __init__(self, path, cfg, binding, step, *, limits=None):
        self.writer = None
        self.cfg = cfg
        self.last_observation = None
        if path is None:
            return
        try:
            self.writer = writer_type()(log_dir=str(path), flush_secs=10)
            interval = limits['evaluation_interval'] if limits else cfg['H']
            self.window = Window(cfg, interval)
            self.scope = training_scope(cfg)
            self.writer.add_text('Run/guide', run_guide(cfg, interval), step)
            metadata = {key: cfg[key] for key in (
                'arm', 'seed', 'H', 'P_shared', 'num_workers', 'devices', 'P', 'P_i', 'model',
                'batch_size', 'microbatch_size', 'precision', 'transport', 'gradient_backend',
                'attention_backend', 'grad_clip_norm', 'evaluation_segments', 'evaluation_device',
                'block_holders', 'optimizer', 'outer_optimizer', 'lr', 'lr_schedule',
                'compute_schedule', 'data_hash')}
            metadata['binding'] = binding
            if limits is not None:
                metadata['run'] = limits
            self.writer.add_text('Run/configuration', '```json\n' + json.dumps(metadata, indent=2) + '\n```', step)
        except Exception as exc:
            self._disable(exc)

    def _disable(self, exc):
        print(f'TensorBoard logging disabled: {exc}', file=sys.stderr, flush=True)
        self.close()

    def close(self):
        writer, self.writer = self.writer, None
        if writer is not None:
            try:
                writer.close()
            except Exception as exc:
                print(f'TensorBoard close failed: {exc}', file=sys.stderr, flush=True)

    def _log(self, step, values):
        try:
            for tag, value in values.items():
                if type(value) in (int, float):
                    self.writer.add_scalar(tag, value, step)
        except Exception as exc:
            self._disable(exc)

    def round(self, step, number, result, seconds):
        if self.writer is None:
            return
        try:
            cfg = self.cfg
            workers = result['workers']
            values = self.window.add(step, workers, seconds)
            # A round can span 1, 50, or many more updates. Keep these raw
            # diagnostics out of the aligned comparison charts.
            prefix = f"Round_H{cfg['H']}"
            values.update({
                'Run/round': number,
                f'{prefix}/{self.scope}_loss': sum(w['losses']['mean'] for w in workers.values()) / len(workers),
                'Optimizer/learning_rate': schedule(cfg['lr'], step - 1, cfg['compute_schedule'], cfg['lr_schedule']),
                f'{prefix}/wall_seconds': seconds,
                f'{prefix}/targets_per_second': targets_per_step(cfg) * cfg['H'] / seconds if seconds > 0 else None,
                f'{prefix}/post_local_seconds': result['synchronization_seconds'],
            })
            for name, worker in workers.items():
                values[f'{prefix}/local_seconds/{name}'] = worker['seconds']
                for key, metric in [('losses', f'{self.scope}_loss'), ('norms', 'local_gradient_norm')]:
                    for stat, value in (worker[key] or {}).items():
                        if stat != 'count':
                            values[f'{prefix}/{metric}_{stat}/{name}'] = value
            self._log(step, values)
        except Exception as exc:
            self._disable(exc)

    def evaluation(self, value):
        if self.writer is None:
            return
        try:
            metrics = comparison_metrics(self.cfg, value)
            # Retain the original full-model tags for overlays with older runs.
            metrics.update({f'Evaluation/{key}': value.get(key) for key in
                            ('target_count', 'perplexity', 'bits_per_byte', 'assembly_seconds',
                             'evaluation_seconds', 'estimated_evaluation_flops', 'estimated_diagnostic_flops',
                             'monitor_rank', 'diagnostic_seconds_max')})
            metrics['Loss/' + value['split']] = value['loss']
            self._log(value['step'], metrics)
        except Exception as exc:
            self._disable(exc)

    def observation(self, report):
        if self.writer is None or self.last_observation == report['steps']:
            return
        self.last_observation = report['steps']
        metrics = {f'Communication/{key}': value for key, value in report['communication'].items()}
        for category in ('by_category', 'payload_by_category'):
            for name, count in report['communication'][category].items():
                metrics[f'Communication/{category}/{name}'] = count
        for name, profile in report['resources'].items():
            for key, value in profile.items():
                metrics[f'Memory/{key}/{name}'] = value
        for name, count in report['clipped_updates'].items():
            metrics[f'Optimizer/clipped_updates/{name}'] = count
        for key in ('training_targets', 'estimated_training_flops', 'checkpoint_bytes_written'):
            metrics['Compute/' + key] = report.get(key)
        for key in ('elapsed_child_seconds', 'training_round_wall_seconds', 'local_compute_seconds_sum',
                    'synchronization_seconds', 'data_verification_seconds'):
            metrics['Performance/' + key] = report.get(key)
        self._log(report['steps'], metrics)

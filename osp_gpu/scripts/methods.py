"""Profiled C4 launch settings for DiLoCo, SDP and their combination."""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path

from ..comparison import subnetwork_assignment
from ..ownership import assignment_for
from ..run import launch, resolve
from ..utils import write
from .ddp import has_5090_pair, profile_launch


def tuned_spec(plan, *, microbatch=None, evaluation_batch=8, parallel_monitor=True, bench=False):
    """Keep the matched plan, synchronization interval and effective batch intact."""
    _, base, _ = resolve(plan)
    layers = base['model']['n_layer']
    if (base['kind'] != 'lm' or base['family'] not in ('D', 'O', 'C') or base['num_workers'] != 2
            or (layers, base['P']) not in ((3, 59905024), (12, 150846208))
            or base['batch_size'] != 512 or base['model']['block_size'] != 1024
            or base['model']['vocab_size'] != 32000 or base['dataset'].get('path') != 'allenai/c4'
            or base['precision'] != 'bfloat16' or base['attention_backend'] != 'flash'
            or base['transport'] != 'nccl' or not plan['execution'].get('concurrent', True)):
        raise ValueError('expected a two-worker 60M/150M C4 DiLoCo, SDP or combined plan')
    if base['family'] != 'D':
        expected = subnetwork_assignment(layers)['block_holders']
        # Preserve the original two-GPU 150M profile with shared endpoints.
        legacy = layers == 12 and base['block_holders'] == assignment_for(layers, workers=2)
        if not legacy and base['block_holders'] != expected:
            raise ValueError('expected the matched or profiled C4 block assignment')
    spec = deepcopy(plan)
    if microbatch is None:
        microbatch = 128 if layers == 3 else (48 if base['family'] == 'D' else 64)
    spec['training']['microbatch_size'] = microbatch
    spec['execution'].update(compile_local=True, parallel_monitor=parallel_monitor,
                             evaluation_batch_size=evaluation_batch)
    if bench:
        run = spec['run']
        steps = 8 if base['family'] == 'O' else base['H']
        if steps > 50 or steps > run['steps'] or run.get('quality_target') is not None:
            raise ValueError('benchmark needs a fixed plan covering 8 SDP steps or one interval up to 50')
        run.update(steps=steps, evaluation_interval=steps, checkpoint_interval=steps,
                   max_sessions=1, seconds=min(300, run['seconds']), allow_data_reuse=False)
    spec, cfg, _ = resolve(spec)
    return spec, cfg


def benchmark_metrics(output):
    """The only D50/C50 round includes compilation. Do not extrapolate it as warm throughput."""
    report = json.loads((output / 'report.json').read_text())
    cfg = report['config']
    steps = 8 if cfg['family'] == 'O' else cfg['H']
    if (report['status'] != 'complete' or report['steps'] != steps or
            [v['step'] for v in report['evaluations']] != [0, steps]):
        raise ValueError('incomplete method benchmark')
    monitor = report['evaluations'][-1]
    return {
        'steps': steps,
        'training_targets_per_second_including_compile':
            report['training_targets'] / report['training_round_wall_seconds'],
        'monitor_targets': monitor['target_count'],
        'final_monitor_loss': monitor['loss'],
        'evaluation_seconds': monitor['evaluation_seconds'],
        'assembly_seconds': monitor['assembly_seconds'],
        'peak_allocated_mib_by_process': {
            name: value['cuda_peak_allocated'] / 2**20 for name, value in report['resources'].items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'bench'))
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--experiment-dir', type=Path, required=True)
    parser.add_argument('--tensorboard-dir', type=Path, required=True)
    parser.add_argument('--microbatch', type=int)
    parser.add_argument('--eval-batch', type=int, default=8)
    parser.add_argument('--monitor', type=int, choices=(0, 1), default=1)
    parser.add_argument('--preview', action='store_true')
    args = parser.parse_args()
    bench = args.action == 'bench'
    spec, cfg = tuned_spec(json.loads(args.config.read_text()), microbatch=args.microbatch,
                           evaluation_batch=args.eval_batch, parallel_monitor=bool(args.monitor), bench=bench)
    group = (f"{args.experiment_dir.name}-{cfg['arm'].lower()}-{'bench' if bench else 'tuned'}"
             f"-mb{cfg['microbatch_size']}-eval{cfg['evaluation_batch_size']}"
             f"-{'parallel' if args.monitor else 'snapshot'}")
    directory = args.experiment_dir.with_name(group)
    if args.preview:
        print(json.dumps({'experiment_dir': str(directory), 'spec': spec}, indent=2))
        return
    if not has_5090_pair() and args.microbatch is None:
        parser.error('these presets target two RTX 5090s. Specify a tested microbatch on other GPUs')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    os.environ.setdefault('TORCHINDUCTOR_COMPILE_THREADS', '2')
    runner = profile_launch if bench else launch
    result = runner(spec, experiment_dir=directory, tensorboard=True, tensorboard_dir=args.tensorboard_dir)
    print(json.dumps(result, indent=2))
    if result['status'] == 'failed':
        raise SystemExit(1)
    if bench and result['status'] == 'complete':
        output = Path(result['output'])
        summary = dict(benchmark_metrics(output), supervised_seconds=result['elapsed_seconds'])
        write(output / 'benchmark.json', summary)
        print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()

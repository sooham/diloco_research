"""Tune native DDP batching without rewriting the matched experiment plans."""
import argparse
from copy import deepcopy
import csv
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import tempfile

from ..run import launch, resolve
from ..utils import write


def profile_launch(spec, **kwargs):
    """Record both worker and evaluator memory on each physical GPU during a short trial."""
    if not shutil.which('nvidia-smi'):
        return launch(spec, **kwargs)
    fields = 'timestamp,index,utilization.gpu,utilization.memory,memory.used,power.draw,temperature.gpu,clocks.sm'
    with tempfile.TemporaryFile() as samples:
        command = ['nvidia-smi', '--query-gpu=' + fields, '--format=csv,nounits', '-lms', '250']
        with subprocess.Popen(command, stdout=samples) as monitor:
            try:
                result = launch(spec, **kwargs)
            finally:
                monitor.terminate()
        samples.seek(0)
        with (Path(result['output']) / 'gpu.csv').open('wb') as out:
            shutil.copyfileobj(samples, out)
        return result


def has_5090s(count):
    """Keep previews CUDA-free and fall back to the original preset on unknown hosts."""
    try:
        output = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'],
            text=True, stderr=subprocess.DEVNULL, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return False
    return count in (2, 4) and output.splitlines() == ['NVIDIA GeForce RTX 5090'] * count


def has_5090_pair():
    return has_5090s(2)


def four_gpu_profile(cfg):
    """Only the two measured C4 shapes. No assumptions about the interconnect."""
    m = cfg['model']
    if (cfg['num_workers'] != 4 or cfg['kind'] != 'lm'
            or cfg['dataset'].get('path') != 'allenai/c4' or cfg['precision'] != 'bfloat16'
            or cfg['attention_backend'] != 'flash' or cfg['transport'] != 'nccl'
            or m['n_layer'] != 12 or m['block_size'] != 1024 or m['vocab_size'] != 32000
            or m['mlp_ratio'] != 4 or m['position_encoding'] != 'rope' or m['norm'] != 'rmsnorm'
            or m['activation'] != 'swiglu' or m['linear_bias'] or m['residual_init'] != 'global_depth'):
        return False
    return (m['n_embd'], m['n_head'], m['head_dim']) in ((896, 16, 64), (1536, 12, 128))


def profile_depth(model):
    """Identify the two profiled C4 shapes independently of positions and norms."""
    if (model.get('kind') == 'lm' and model['n_embd'] == 896 and model['n_head'] == 16
            and model['head_dim'] == 64 and model['mlp_ratio'] == 4
            and model['block_size'] == 1024 and model['vocab_size'] == 32000
            and model['n_layer'] in (3, 12)):
        return model['n_layer']
    return None


def tuned_spec(plan, microbatch=None, evaluation_batch=None, compile_ddp=None, *,
               fused_ce=None, bench=False, preset=False, rtx5090=False, ddp_monitor=None):
    spec = deepcopy(plan)
    execution = spec['execution']
    if spec['experiment']['arm'] != 'R' or execution.get('gradient_backend') != 'ddp':
        raise ValueError('this launcher only accepts native DDP plans')
    if preset:
        _, base, _ = resolve(plan)
        # Restrict larger batches to the model and hardware used for profiling.
        profiles = {3: (128, 8), 12: (48, 8)} if rtx5090 else {3: (64, 4)}
        depth = profile_depth(base['model'])
        settings = None
        if rtx5090 and four_gpu_profile(base) and base['batch_size'] == 512:
            settings = (16 if base['model']['n_embd'] == 1536 else 8, 4)
        elif (depth in profiles and base['num_workers'] == 2 and base['batch_size'] == 512
                and base['dataset'].get('path') == 'allenai/c4' and base['precision'] == 'bfloat16'
                and base['attention_backend'] == 'flash'):
            settings = profiles[depth]
        if settings is not None:
            train_batch, eval_batch = settings
            if compile_ddp is None:
                compile_ddp = True
            if fused_ce is None:
                fused_ce = compile_ddp
            if compile_ddp and microbatch is None:
                if fused_ce:
                    microbatch = train_batch
                elif base['num_workers'] == 2:
                    microbatch = 32
            if evaluation_batch is None and compile_ddp:
                evaluation_batch = eval_batch
            if rtx5090 and ddp_monitor is None and compile_ddp and base['evaluation_segments'] >= base['num_workers']:
                ddp_monitor = True
    if microbatch is not None:
        spec['training']['microbatch_size'] = microbatch
    if evaluation_batch is not None:
        execution['evaluation_batch_size'] = evaluation_batch
    if compile_ddp is not None:
        execution['compile_ddp'] = compile_ddp
    if fused_ce is not None:
        execution['fused_ce'] = fused_ce
    if ddp_monitor is not None:
        execution['ddp_monitor'] = ddp_monitor
    if bench:
        limits = spec['run']
        if limits['steps'] < 8 or limits.get('quality_target') is not None:
            raise ValueError('use a fixed-step plan with at least eight steps for benchmarking')
        limits.update(steps=8, evaluation_interval=8, checkpoint_interval=8,
                      seconds=min(300, limits['seconds']), max_sessions=1)
    spec, cfg, _ = resolve(spec)
    if cfg['kind'] != 'lm':
        raise ValueError('expected a language model')
    return spec, cfg


def benchmark_metrics(output):
    """Exclude the first two steps from throughput, but keep all supervised time."""
    report = json.loads((output / 'report.json').read_text())
    rows = [json.loads(line) for line in (output / 'rounds.jsonl').read_text().splitlines()]
    if (report['status'] != 'complete' or [r['step'] for r in rows] != list(range(1, 9))
            or [e['step'] for e in report['evaluations']] != [0, 8]):
        raise ValueError('incomplete DDP benchmark')
    times = [r['round_wall_seconds'] for r in rows[2:]]
    last = report['evaluations'][-1]
    peak = {}
    if (output / 'gpu.csv').exists():
        with (output / 'gpu.csv').open() as samples:
            for row in csv.reader(samples, skipinitialspace=True):
                if len(row) == 8 and row[1].isdigit() and row[4].isdigit():
                    peak[row[1]] = max(peak.get(row[1], 0), int(row[4]))
    return {
        'first_step_seconds': rows[0]['round_wall_seconds'],
        'median_step_seconds': statistics.median(times),
        'training_targets_per_second': report['training_targets'] / len(rows) / statistics.mean(times),
        'final_monitor_loss': last['loss'],
        'evaluation_seconds': last['evaluation_seconds'],
        'assembly_seconds': last['assembly_seconds'],
        'sampled_peak_mib_by_physical_gpu': peak,
        'peak_allocated_mib_by_process': {
            name: v['cuda_peak_allocated'] / 2**20 for name, v in report['resources'].items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'bench'))
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--experiment-dir', type=Path, required=True)
    parser.add_argument('--tensorboard-dir', type=Path, required=True)
    parser.add_argument('--microbatch', type=int)
    parser.add_argument('--eval-batch', type=int)
    parser.add_argument('--compile', type=int, choices=(0, 1))
    parser.add_argument('--fused-ce', type=int, choices=(0, 1))
    parser.add_argument('--ddp-monitor', type=int, choices=(0, 1))
    parser.add_argument('--hardware', choices=('auto', '5090', 'original'), default='auto')
    parser.add_argument('--preset', action='store_true', help='use profiled two-worker C4 defaults')
    parser.add_argument('--preview', action='store_true')
    args = parser.parse_args()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    bench = args.action == 'bench'
    plan = json.loads(args.config.read_text())
    rtx5090 = args.hardware == '5090' or (args.preset and args.hardware == 'auto'
                                        and has_5090s(plan['experiment'].get('workers', 4)))
    spec, cfg = tuned_spec(plan, args.microbatch,
                           args.eval_batch, None if args.compile is None else bool(args.compile),
                           fused_ce=None if args.fused_ce is None else bool(args.fused_ce),
                           ddp_monitor=None if args.ddp_monitor is None else bool(args.ddp_monitor),
                           rtx5090=rtx5090,
                           bench=bench, preset=args.preset)
    compiled = cfg.get('compile_ddp', False)
    if compiled:
        os.environ.setdefault('TORCHINDUCTOR_COMPILE_THREADS', '2')
    suffix = 'bench' if bench else 'tuned'
    group = (f"{args.experiment_dir.name}-ddp-{suffix}-mb{cfg['microbatch_size']}"
             f"-eval{cfg['evaluation_batch_size']}-{'compiled' if compiled else 'eager'}")
    if cfg.get('fused_ce'):
        group += '-fused-ce'
    if cfg.get('ddp_monitor'):
        group += '-replicas'
    directory = args.experiment_dir.with_name(group)
    if args.preview:
        print(json.dumps({'experiment_dir': str(directory), 'spec': spec}, indent=2))
        return
    runner = profile_launch if bench else launch
    result = runner(spec, experiment_dir=directory, tensorboard=True, tensorboard_dir=args.tensorboard_dir)
    print(json.dumps(result, indent=2))
    if result['status'] == 'failed':
        raise SystemExit(1)
    if bench and result['status'] == 'complete':
        output = Path(result['output'])
        summary = {**benchmark_metrics(output), 'supervised_seconds': result['elapsed_seconds']}
        write(output / 'benchmark.json', summary)
        print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()

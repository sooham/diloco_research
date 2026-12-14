"""Bounded four-GPU C4 training profiles, using the normal supervisor and ledgers."""
import argparse
import json
import os
from pathlib import Path

from ..comparison import specifications
from ..corpus import prepare
from ..run import resolve
from ..utils import write
from .ddp import benchmark_metrics, profile_launch


def plan(cache, scale, arm, variant, microbatch=8, *, warm_local=False):
    """Use the same C4 prefix, initialization, assignment and monitor in each pair."""
    spec = specifications('screening', 50, 600, cache, workers=4, model_scale=scale)[arm]
    data = spec['dataset']
    data['splits'] = {k: data['splits'][k] for k in ('train', 'monitor')}
    data['splits']['train']['max_bytes'] = 128 * 2**20
    ddp = arm == 'R'
    local = arm in ('D50', 'C50')
    if warm_local and not local:
        raise ValueError('warm_local requires D50 or C50')
    # Both local profiles use 13,107,200 targets. The four-interval profile
    # trades effective batch size for three observations after compilation.
    steps, batch = (50, 64) if local else (8, 512)
    if warm_local:
        steps, batch = 200, 16
    spec['training'].update(batch_size=batch, microbatch_size=microbatch)
    spec['run'].update(steps=steps, evaluation_interval=steps, checkpoint_interval=steps)
    execution = spec['execution']
    execution.update(evaluation_segments=128, evaluation_batch_size=4,
                     ddp_monitor=ddp, parallel_monitor=not ddp)
    if variant == 'compiled':
        if ddp:
            execution.update(compile_ddp=True, fused_ce=True)
        else:
            execution['compile_local'] = True
    elif variant != 'stock':
        raise ValueError('unknown execution variant')
    return resolve(spec)[0]


def local_metrics(output):
    report = json.loads((output / 'report.json').read_text())
    rows = [json.loads(line) for line in (output / 'rounds.jsonl').read_text().splitlines()]
    expected = list(range(50, report['steps'] + 1, 50))
    if (report['status'] != 'complete' or report['steps'] not in (50, 200)
            or [row['step'] for row in rows] != expected
            or [e['step'] for e in report['evaluations']] != [0, report['steps']]):
        raise ValueError('incomplete local benchmark')
    result = dict(training_targets_per_second_including_startup=(
        report['training_targets'] / report['training_round_wall_seconds']),
        final_monitor_loss=report['evaluations'][-1]['loss'])
    if len(rows) > 1:
        seconds = sum(row['round_wall_seconds'] for row in rows[1:])
        result['training_targets_per_second'] = report['training_targets'] * (len(rows) - 1) / len(rows) / seconds
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'preview', 'bench'))
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--scale', choices=('150M', '400M'), default='150M')
    parser.add_argument('--arm', choices=('R', 'O', 'C50', 'D50'), default='R')
    parser.add_argument('--variant', choices=('stock', 'compiled'), default='stock')
    parser.add_argument('--microbatch', type=int, default=8)
    parser.add_argument('--warm-local', action='store_true',
                        help='D50/C50 only, use four intervals at batch 16 per worker and time intervals 2–4')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    spec = plan(args.cache, args.scale, args.arm, args.variant, args.microbatch,
                warm_local=args.warm_local)
    if args.action == 'preview':
        print(json.dumps(spec, indent=2))
        return
    if args.action == 'prepare':
        manifest, _ = prepare(spec['data_root'], spec['dataset'], resume=True)
        print(manifest['hash'])
        return
    if args.output is None:
        parser.error('bench requires a fresh --output directory')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    os.environ.setdefault('TORCHINDUCTOR_COMPILE_THREADS', '2')
    result = profile_launch(spec, output=args.output)
    print(json.dumps(result), flush=True)
    if result['status'] != 'complete':
        raise SystemExit(1)
    if args.arm in ('R', 'O'):
        summary = benchmark_metrics(args.output)
    else:
        summary = local_metrics(args.output)
    write(args.output / 'benchmark.json', summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()

"""Stress-test command line. 'plan', 'preview' and 'check' are metadata-only."""
import argparse
import os
from pathlib import Path
import shutil

from ..guard import locked
from .plan import P, build, confirmation, generate, read
from .study import Study


def preview(root, plan):
    print(f"Study directory  {root}")
    print("44 research slots (20 screens and up to 24 confirmations), 24 holdouts, 81,540 seconds")
    print('Stage A  tiny reductions/restart/reconstruction/equivalence, then', *plan['probes'])
    print('ID    Model   Arm   Coverage  Steps   Rounds    Sec     TF/step   Modeled GB/sync')
    for key, row in plan['screens'].items():
        print(f"{key:<5} {row['scale']:<7} {row['arm']:<6} {row['coverage']:>6.0%} "
              f"{row['steps']:>7} {row['rounds']:>8} {row['seconds']:>7} "
              f"{row['flops_per_step']/1e12:>11.4f} {row['modeled_per_sync']/1e9:>11.4f}")
        if key in ('B3', 'C3'):
            print('  Freeze Q from the three step-1600 observations before continuing')
    for name, order in plan['order'].items():
        print('D', name, *order)
    total = sum(plan['checkpoint_bytes'].values())
    print(f"Checkpoint payload estimate {total/2**30:.2f} GiB + {P['reserve_bytes']/2**30:.0f} GiB reserve")
    if root.exists():
        print(f"Currently free {shutil.disk_usage(root).free/2**30:.2f} GiB")
    print('Metadata only. No data preparation, GPU use or training.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    gpu = {'a', 'b', 'b-calibrate', 'c', 'c-calibrate', 'd', 'd-150', 'd-400', 'holdout'}
    commands = gpu | {'plan', 'check', 'preview', 'status', 'prepare', 'select', 'holdout-select', 'analyze', 'export'}
    parser.add_argument('command', choices=sorted(commands))
    parser.add_argument('--root', type=Path, default=Path('.stress'))
    parser.add_argument('--full-c4', type=Path, default=Path('/workspace/osp-data/c4-full'))
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--execute', action='store_true', help='explicitly enable the requested GPU stage')
    args = parser.parse_args()
    cmd, root = args.command, args.root.expanduser().resolve()
    if cmd in gpu and not args.execute:
        parser.error('GPU stage disabled. Preview with make stress-preview. A launch requires STRESS_EXECUTE=1.')
    source = args.full_c4.resolve()
    if root == source or root.is_relative_to(source) or source.is_relative_to(root):
        parser.error('the study must have its own directory outside the full C4 cache')
    if cmd == 'preview':
        return preview(root, build(root)[1])
    if cmd == 'status':
        for path in sorted((root / 'attempts').glob('*.json')):
            entry = read(path)
            print(path.stem, entry['status'], entry.get('reason', ''), entry.get('elapsed', ''))
        print(read(root / 'clock.json') if (root / 'clock.json').exists() else 'Study clock has not started.')
        return
    if not (root / 'plans/matrix.json').exists() and cmd != 'plan':
        parser.error('create the metadata first with make stress-plan')
    with locked(root):
        specs, plan = generate(root, check=cmd != 'plan')
        if cmd in ('plan', 'check'):
            # Exercise every possible winner through resolve without freezing any Q or D config.
            for stage in P['models']:
                for i in range(4, 10):
                    confirmation(specs, plan, stage, stage + str(i), 1.0)
            return preview(root, plan)
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        os.environ.setdefault('TORCHINDUCTOR_COMPILE_THREADS', '2')
        study = Study(root, specs, plan)
        if cmd == 'prepare':
            study.prepare(args.full_c4.resolve(), args.threads)
        elif cmd == 'a':
            study.stage_a()
        elif cmd in ('b', 'c', 'b-calibrate', 'c-calibrate'):
            study.screen(cmd[0].upper(), calibration=cmd.endswith('calibrate'))
        elif cmd == 'select':
            choices, _ = study.selections(create=True)
            print({k: v['winner'] for k, v in choices.items()})
        elif cmd in ('d', 'd-150', 'd-400'):
            for stage, model in P['models'].items():
                if cmd == 'd' or cmd == 'd-' + model['scale'][:-1]:
                    study.confirm(stage)
        elif cmd == 'holdout-select':
            study.select_holdouts()
        elif cmd == 'holdout':
            study.holdouts()
        elif cmd == 'analyze':
            study.analyze()
        elif cmd == 'export':
            study.export()


if __name__ == '__main__':
    main()

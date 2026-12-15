"""Run and archive one ordered Phase C slot. A completed slot is verified on reentry."""
import argparse
from functools import partial
from pathlib import Path
import os
from statistics import median

from ..guard import locked
from ..run import launch
from ..stress import study
from ..stress.operations import hardware
from ..stress.plan import generate, read
from ..tensorboard_logging import writer_type
from .stage_b_evidence import copy_slot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('slot', choices=[f'C{i}' for i in range(1, 10)])
    parser.add_argument('--root', type=Path, default=Path('.stress'))
    parser.add_argument('--destination', type=Path, required=True)
    parser.add_argument('--execute', action='store_true', required=True)
    args = parser.parse_args()
    root, destination = args.root.resolve(), args.destination.resolve()
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    os.environ.setdefault('TORCHINDUCTOR_COMPILE_THREADS', '2')
    with locked(root):
        specs, plan = generate(root, check=True)
        controller = study.Study(root, specs, plan)
        controller.prepared()
        controller.stage_a_check()
        controller.screen_reports('B')
        if hardware() != read(controller.gates / 'hardware.json'):
            raise ValueError('Stage A hardware or revision changed')
        order = controller.screens('C')
        index = order.index(args.slot)
        for prior in order[:index]:
            controller.report(prior, specs[prior])
        if index >= 3:
            controller.target('C')
            if read(destination / 'protocol/C-Q.json') != read(controller.gates / 'C-Q.json'):
                raise ValueError('published 400M calibration differs from study')
        writer_type()
        tb = root / 'tensorboard' / args.slot
        study.launch = partial(launch, tensorboard=True, tensorboard_dir=tb)
        controller.train('c', args.slot, specs[args.slot])
        if index == 2:
            q = controller.target('C', create=True)
            losses = [next(e['loss'] for e in read(destination / 'runs' / k / 'report.json')['evaluations']
                           if e['step'] == 1600) for k in order[:2]]
            losses.append(next(e['loss'] for e in read(controller.runs / args.slot / 'report.json')['evaluations']
                               if e['step'] == 1600))
            if median(losses) + 0.02 != q:
                raise ValueError('400M target failed independent check')
            print('400M calibration', losses, 'Q', q, flush=True)
        copy_slot(root, args.slot, destination)


if __name__ == '__main__':
    main()

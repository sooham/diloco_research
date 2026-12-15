"""Run one confirmation in the frozen permutation and verify its evidence.

Re-entering a completed slot rechecks its evidence without another launch.
Use stage_d_evidence for a CPU-only export.
"""
import argparse
from functools import partial
import os
from pathlib import Path

from ..guard import locked
from ..run import launch
from ..stress import study
from ..stress.operations import hardware
from ..stress.plan import P, read
from ..tensorboard_logging import writer_type
from .stage_d_evidence import copy_protocol, copy_slot, selected_jobs


def execute(root, slot, destination):
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    os.environ.setdefault('TORCHINDUCTOR_COMPILE_THREADS', '2')
    with locked(root):
        controller, jobs = selected_jobs(root, slot)
        for prior, spec in jobs.items():
            if prior == slot:
                break
            controller.report(prior, spec)
        if hardware() != read(controller.gates / 'hardware.json'):
            raise ValueError('Stage A hardware or revision changed')
        writer_type()
        copy_protocol(controller, slot, destination)
        scale = P['models'][slot.split('-')[1]]['scale']
        previous = study.launch
        study.launch = partial(launch, tensorboard=True, tensorboard_dir=root / 'tensorboard' / slot)
        try:
            controller.train('d-' + scale[:-1], slot, jobs[slot])
        finally:
            study.launch = previous
        copy_slot(controller, slot, jobs[slot], destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('slot')
    parser.add_argument('--root', type=Path, default=Path('.stress'))
    parser.add_argument('--destination', type=Path, required=True)
    parser.add_argument('--execute', action='store_true', required=True)
    args = parser.parse_args()
    execute(args.root.resolve(), args.slot, args.destination.resolve())


if __name__ == '__main__':
    main()

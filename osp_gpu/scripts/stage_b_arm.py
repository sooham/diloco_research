"""Run one ordered Stage B slot through the frozen Study with native TensorBoard."""
import argparse
from functools import partial
import os
from pathlib import Path

from ..guard import locked
from ..run import launch
from ..stress import study
from ..stress.operations import hardware
from ..stress.plan import generate, read
from ..tensorboard_logging import writer_type


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('slot', choices=[f'B{i}' for i in range(1, 12)])
    parser.add_argument('--root', type=Path, default=Path('.stress'))
    parser.add_argument('--execute', required=True, action='store_true')
    args = parser.parse_args()
    root = args.root.resolve()
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    os.environ.setdefault('TORCHINDUCTOR_COMPILE_THREADS', '2')
    with locked(root):
        specs, plan = generate(root, check=True)
        controller = study.Study(root, specs, plan)
        controller.prepared()
        controller.stage_a_check()
        if hardware() != read(controller.gates / 'hardware.json'):
            raise ValueError('Stage A hardware or revision changed')
        order = controller.screens('B')
        index = order.index(args.slot)
        for prior in order[:index]:
            controller.report(prior, specs[prior])
        if index >= 3:
            controller.target('B')
        writer_type()
        # This is the same optional mirror as the runner's --tensorboard flag.
        # Only the supervisor sees these arguments. The bound spec is unchanged.
        tb = root / 'tensorboard' / args.slot
        study.launch = partial(launch, tensorboard=True, tensorboard_dir=tb)
        controller.train('b', args.slot, specs[args.slot])
        if index == 2:
            print('Frozen B target', controller.target('B', create=True))
        report = controller.report(args.slot, specs[args.slot], verify_files=True)
        print(args.slot, report['steps'], report['evaluations'][-1]['loss'], flush=True)


if __name__ == '__main__':
    main()

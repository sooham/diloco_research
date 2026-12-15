"""Run Stage E with one clock for preparation, 24 long runs and verification."""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import signal
import threading
import time

from ..data import validate_capacity
from ..data_verification import verify_data
from ..guard import locked
from ..run import launch, resolve
from ..scripts.stage_b_evidence import copy_attempt
from ..scripts.stage_d_evidence import copy_training_logs
from ..stress.data import prepare_study
from ..stress.operations import checked_report, hardware, sample, space
from ..stress.plan import GPU, digest, freeze, read
from ..stress.study import Study
from ..tensorboard_logging import writer_type
from ..utils import file_hash, write
from .plan import E, calibration, generate, names, projection


def clock(root, plans):
    times = read(root / 'clock.json')
    if (times['identity'] != digest(plans) or times['seconds'] != E['seconds']
            or times['deadline'] != times['start'] + E['seconds'] or time.time() < times['start']):
        raise ValueError('invalid Stage E clock or configuration identity')
    return times


@contextmanager
def reservation(root, plans, slot, *, monitor=False):
    """A single attempt per slot. Gaps between invocations also count."""
    path = root / 'attempts' / (slot + '.json')
    if path.exists() or any(read(p)['status'] == 'running' for p in path.parent.glob('*.json')):
        raise ValueError('existing or unsettled reservation')
    limits = clock(root, plans)
    started = time.time()
    remaining = limits['deadline'] - started
    if remaining < 1:
        raise TimeoutError('Stage E wall time exhausted')

    def expired(*_):
        raise RuntimeError('Stage E deadline reached')

    stop = threading.Event()
    watcher = threading.Thread(target=sample, args=(path.with_suffix('.jsonl'), stop), daemon=True)
    item = dict(bucket='e', started=started, status='running', limit=remaining)
    write(path, item)
    previous = signal.signal(signal.SIGALRM, expired)
    try:
        signal.setitimer(signal.ITIMER_REAL, remaining)
        if monitor:
            watcher.start()
        yield item
        item['status'] = 'complete'
    except BaseException as exc:
        item.update(status='incomplete', reason=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        stop.set()
        if watcher.is_alive():
            watcher.join(timeout=4)
        item['elapsed'] = time.time()-started
        write(path, item)


def prepare(root, previous, full, threads):
    if any(root == other or root in other.parents or other in root.parents for other in (previous, full)):
        raise ValueError('Stage E requires a separate study directory')
    start = time.time()
    specs, plans = generate(root, check=False)
    if (root/'clock.json').exists():
        clock(root, plans)
        if read(root / 'attempts/prepare.json')['status'] != 'complete':
            raise ValueError('unsettled or failed preparation')
        return
    freeze(root / 'clock.json', dict(identity=digest(plans), start=start, seconds=E['seconds'],
                                     deadline=start + E['seconds']))
    with reservation(root, plans, 'prepare') as item:
        estimate = projection(previous, plans)
        freeze(root / 'gates/projection.json', estimate)
        space(root, estimate['checkpoint_bytes'] + 3 * 2**30)
        devices = hardware()
        if devices != read(previous / 'gates/hardware.json'):
            raise ValueError('hardware differs from validated Stage A configuration')
        freeze(root / 'gates/hardware.json', devices)
        spec = specs[names('400M')[-1]]
        data = prepare_study(full, spec, threads)
        cfg = resolve(spec)[1]
        receipt = verify_data(spec['data_root'], spec['dataset'])
        validate_capacity(cfg, spec['data_root'], verified=receipt, required_steps=E['steps'])
        old = read(previous / 'c4/manifest.json')
        new = receipt['manifest']
        if (data['segments']['train'] < 640000 or data['usable_training_targets'] < 655360000
                or any(old['splits'][s] != new['splits'][s] for s in ('monitor','tune','holdout'))
                or file_hash(root / 'c4/tokenizer.model') != file_hash(previous / 'c4/tokenizer.model')):
            raise ValueError('Stage E capacity, tokenizer or validation split mismatch')
        if time.time() + estimate['training_seconds'] >= start + E['seconds']:
            raise TimeoutError('insufficient remaining projected training time')
        freeze(root / 'gates/data.json', data)
        item.update(hash=data['hash'], reason='verified')
        print('Prepared', data, 'estimated training hours', estimate['training_seconds']/3600)


def report(root, slot, spec, *, tensors=False):
    attempt = read(root / 'attempts' / (slot+'.json'))
    path = root / 'runs' / slot
    if (attempt['status'] != 'complete' or attempt['reason'] != 'step_cap'
            or attempt['report'] != file_hash(path/'report.json') or attempt['rounds'] != file_hash(path/'rounds.jsonl')
            or attempt['hardware'] != read(root/'gates/hardware.json') or attempt['elapsed'] > attempt['limit']):
        raise ValueError(f'invalid evidence for {slot}')
    return checked_report(root, slot, spec, read(root/'gates/data.json')['hash'], verify_files=tensors)


def calibrate(root, scale, specs, *, create=False):
    ids = names(scale)[:4]
    references = {k:report(root,k,specs[k])['evaluations'] for k in ids}
    hashes = {k:file_hash(root/'runs'/k/'report.json') for k in ids}
    values = calibration(scale, references, hashes)
    path = root/'gates'/(scale+'-Q.json')
    if create:
        freeze(path, values)
    if read(path) != values:
        raise ValueError('changed Stage E calibration')
    return values


def publish_protocol(root, out, specs, plans):
    for scale, plan in plans.items():
        destination = out/scale/'protocol'
        freeze(destination/'matrix.json', plan)
        for slot in names(scale):
            freeze(destination/(slot+'.json'), specs[slot])
        for rel in ('c4/manifest.json','gates/data.json','gates/projection.json','clock.json','attempts/prepare.json'):
            freeze(destination/Path(rel).name, read(root/rel))


def run(root, slot, out):
    specs, plans = generate(root)
    clock(root, plans)
    scale = slot.split('-')[1]
    ids = names(scale)
    if (read(root/'attempts/prepare.json')['status'] != 'complete'
            or read(root/'gates/data.json')['hash'] != read(root/'c4/manifest.json')['hash']):
        raise ValueError('Stage E preparation gate failed')
    dest = out/scale
    publish_protocol(root, out, specs, plans)
    for k in specs:
        if k == slot:
            break
        report(root, k, specs[k])
        if file_hash(out/k.split('-')[1]/'runs'/k/'report.json') != file_hash(root/'runs'/k/'report.json'):
            raise ValueError(f'previous export changed for {k}')
    if slot not in ids[:4]:
        if calibrate(root, scale, specs) != read(dest/'protocol'/f'{scale}-Q.json'):
            raise ValueError('published targets changed')
    spec, plan = specs[slot], plans[scale]
    config = plan['configs'][slot]
    path = root/'runs'/slot
    if not (root/'attempts'/(slot+'.json')).exists():
        if path.exists() or (root/'tensorboard'/slot).exists():
            raise ValueError('an unexpected previous session exists')
        devices = hardware()
        if devices != read(root/'gates/hardware.json'):
            raise ValueError('Stage E hardware changed')
        space(root, plan['screens'][slot]['checkpoint_estimate'])
        writer_type()
        with reservation(root, plans, slot, monitor=True) as item:
            item.update(hardware=devices, config=config)
            result = launch(spec, output=path, tensorboard=True, tensorboard_dir=root/'tensorboard'/slot)
            if result['status'] != 'complete':
                raise RuntimeError(f'{slot} {result["status"]}')
            result = checked_report(root, slot, spec, read(root/'gates/data.json')['hash'])
            item.update(reason='step_cap', steps=result['steps'], binding=result['binding'],
                        report=file_hash(path/'report.json'), rounds=file_hash(path/'rounds.jsonl'))
    measured = report(root, slot, spec, tensors=True)
    session, = read(path/'ledger.json')['sessions']
    if session['exit_code'] != 0 or session['reason'] or session['status'] != 'complete':
        raise ValueError('Stage E process incomplete')
    copy_training_logs(slot, spec, measured, path, Path(session['tensorboard_dir']), dest)
    copy_attempt(Study(root, specs, plan), slot, dest/'runs'/slot)
    if slot == ids[3]:
        targets = calibrate(root, scale, specs, create=True)
        freeze(dest/'protocol'/f'{scale}-Q.json', targets)
        print('Frozen targets', scale, targets['targets'])


def verify(root, out):
    specs, plans = generate(root)
    with reservation(root, plans, 'verify') as item:
        hashes = {}
        for slot, spec in specs.items():
            measured = report(root, slot, spec, tensors=True)
            scale = slot.split('-')[1]
            path = out/scale/'runs'/slot
            for filename in ('report.json','rounds.jsonl','run.json','ledger.json','session-1.log'):
                if file_hash(path/filename) != file_hash(root/'runs'/slot/filename):
                    raise ValueError(f'{slot} export mismatch at {filename}')
            hashes[slot] = measured['checkpoint_manifest_hash']
        for scale in E['scales']:
            if calibrate(root, scale, specs) != read(out/scale/'protocol'/f'{scale}-Q.json'):
                raise ValueError('calibration verification failed')
        item.update(checkpoint_manifests=hashes, reason='verified')
    print('All Stage E checkpoint tensors and logs verified')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('preview','plan','prepare','run','verify'))
    p.add_argument('--root', type=Path, default=Path('.stress-e'))
    p.add_argument('--previous', type=Path, default=Path('.stress'))
    p.add_argument('--full', type=Path, default=Path('/workspace/osp-data/c4-full'))
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--destination', type=Path, default=GPU/'reports/stress_e')
    p.add_argument('--slot', choices=[n for scale in E['scales'] for n in names(scale)])
    p.add_argument('--execute', action='store_true')
    args = p.parse_args()
    if args.mode=='run' and not (args.slot and args.execute):
        p.error('run requires --slot and --execute')
    root, previous, out = args.root.resolve(), args.previous.resolve(), args.destination.resolve()
    if args.mode == 'preview':
        from .plan import matrix
        plans = {s:matrix(root, s)[1] for s in E['scales']}
        for s, plan in plans.items():
            print(s, 'slots', len(plan['screens']), 'syncs', sum(r['rounds'] for r in plan['screens'].values()))
        if (previous/'attempts/C9.json').exists():
            estimate = projection(previous, plans)
            print('Estimated training hours', estimate['training_seconds']/3600,
                  'checkpoint GiB', estimate['checkpoint_bytes']/2**30)
        return
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    os.environ.setdefault('TORCHINDUCTOR_COMPILE_THREADS','2')
    with locked(root):
        if args.mode == 'plan':
            generate(root, check=False)
        elif args.mode == 'prepare':
            with locked(previous):
                prepare(root, previous, args.full.resolve(), args.threads)
        elif args.mode == 'run':
            with locked(previous):
                run(root, args.slot, out)
        else:
            verify(root,out)


if __name__ == '__main__':
    main()

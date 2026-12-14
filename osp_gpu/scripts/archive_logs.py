"""Archive selected logs or all experiment and TensorBoard outputs."""
import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import re
import shutil
import tempfile


def archive_all(workspace, *, preview=False):
    """Empty both output roots by renaming their contents into one fresh archive."""
    workspace = workspace.resolve()
    runs = workspace / 'osp-runs'
    events = workspace / 'osp-tensorboard'
    archives = workspace / 'osp-log-archive'
    for root in (runs, events, archives):
        if root.is_symlink() or (root.exists() and not root.is_dir()):
            raise ValueError(f'expected a directory, not a link or file: {root}')

    entries = [p for root in (runs, events) if root.exists() for p in sorted(root.iterdir())]
    if not entries:
        print('No experiment or TensorBoard outputs to archive.')
        return
    for path in entries:
        print(path)
    if preview:
        print('All studies shown. No changes made.')
        return

    with ExitStack() as locks:
        # Hold all existing run locks through the move, including runs that
        # have reserved their output but have not written a ledger yet.
        for path in runs.rglob('ledger.lock'):
            if path.is_symlink() or not path.is_file():
                raise ValueError(f'invalid run lock: {path}')
            handle = locks.enter_context(path.open('rb'))
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit(f'Active run at {path.parent}. Nothing archived.')
        for path in runs.rglob('ledger.json'):
            if path.is_symlink() or not path.is_file():
                raise ValueError(f'invalid ledger: {path}')
            status = json.loads(path.read_text()).get('status')
            if status not in ('complete', 'failed', 'paused'):
                raise SystemExit(f'Unsettled run at {path.parent} ({status}). Nothing archived.')

        archives.mkdir(exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%SZ')
        destination = Path(tempfile.mkdtemp(prefix=f'all-{stamp}-', dir=archives))
        print(f'Archive destination: {destination}', flush=True)
        moved = []
        try:
            for path in entries:
                target = destination / path.relative_to(workspace)
                target.parent.mkdir(exist_ok=True)
                path.rename(target)
                moved.append((path, target))
        except BaseException:
            for path, target in reversed(moved):
                if not path.exists() and not path.is_symlink():
                    target.rename(path)
            raise
        print(f'Archived {len(moved)} entries. Plans and datasets are unchanged.')


def archive_logs(workspace, study, *, only=None, preview=False):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', study):
        raise ValueError('study must be a single directory name')
    workspace = workspace.resolve()
    runs = workspace / 'osp-runs' / study
    events = workspace / 'osp-tensorboard' / study
    archives = workspace / 'osp-log-archive'
    for root in (runs, events, archives):
        if root.resolve() != root:
            raise ValueError(f'refusing a redirected directory: {root}')

    # A run can have a relocated event directory. Match its recorded output
    # and binding, and never follow a path from a ledger outside this study.
    by_run = {}
    if only != 'sessions':
        for pointer in events.glob('*/run.json'):
            if pointer.resolve() == pointer:
                info = json.loads(pointer.read_text())
                key = (info.get('output'), info.get('binding'))
                by_run.setdefault(key, []).append(pointer.parent)

    destination = None
    count = 0
    # Include older runs nested in an extra arm directory.
    for pattern in ('*/ledger.json', '*/*/ledger.json'):
        for path in sorted(runs.glob(pattern)):
            run = path.parent
            lock = run / 'ledger.lock'
            if path.resolve() != path or lock.is_symlink() or not lock.is_file():
                print(f'Skipping unverified run {run}')
                continue
            with lock.open('rb') as handle:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    print(f'Skipping active run {run}')
                    continue
                ledger = json.loads(path.read_text())
                status = ledger['status']
                exhausted = len(ledger['sessions']) >= ledger['spec']['run']['max_sessions']
                if status not in ('complete', 'failed') and not (status == 'paused' and exhausted):
                    print(f'Skipping {status} run {run}')
                    continue
                logs = [] if only == 'events' else list(run.glob('session-*.log'))
                for folder in by_run.get((str(run), ledger['binding']), []):
                    logs.extend(folder.glob('events.out.tfevents.*'))
                for log in sorted(logs):
                    if log.is_symlink() or not log.is_file():
                        continue
                    print(log)
                    count += 1
                    if preview:
                        continue
                    if destination is None:
                        archives.mkdir(exist_ok=True)
                        stamp = datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%SZ')
                        destination = Path(tempfile.mkdtemp(prefix=f'{stamp}-', dir=archives))
                    target = destination / log.relative_to(workspace)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(log), str(target))
    if destination:
        print(f'Archived {count} files under {destination}')
    else:
        print(f'{count} eligible files. No changes made.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, required=True)
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument('--study')
    scope.add_argument('--all', action='store_true', help='archive all run and TensorBoard directories')
    parser.add_argument('--only', choices=('events', 'sessions'))
    parser.add_argument('--preview', action='store_true')
    args = parser.parse_args()
    if args.all:
        if args.only:
            parser.error('--only requires --study')
        archive_all(args.workspace, preview=args.preview)
    else:
        archive_logs(args.workspace, args.study, only=args.only, preview=args.preview)

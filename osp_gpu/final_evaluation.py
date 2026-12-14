"""Select and evaluate a completed run's full model on holdout exactly once.

Selection is a read-only model operation: it hashes artifacts and writes a gate,
but constructs no model. Execution reuses checkpoint restoration and full-union
evaluation, never advances training, and keeps a separate one-attempt ledger.
"""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
import time

from .checkpoint import read_record
from .data_verification import verify_data, check_verification
from .guard import locked, reserve, finish, supervise
from .metrics import communication, evaluation_flops
from .run import resolve
from .runtime import ProcessTraining
from .utils import canonical, file_hash, write


def selected_run(root):
    """Only the checkpoint named by a settled, intact completed run is eligible."""
    root = Path(root).resolve()
    spec, cfg, arguments = resolve(json.loads((root / 'run.json').read_text()))
    report = json.loads((root / 'report.json').read_text())
    ledger = json.loads((root / 'ledger.json').read_text())
    if cfg['kind'] != 'lm' or 'holdout' not in cfg['dataset'].get('splits', {}):
        raise ValueError('final evaluation requires a separately prepared LM holdout')
    cfg['data_hash'] = report['config']['data_hash']
    binding = sha256(canonical({'spec': spec, 'config': cfg})).hexdigest()
    if (ledger.get('format') != 4 or ledger['status'] != 'complete' or report['status'] != 'complete'
            or ledger['spec'] != spec or ledger['binding'] != binding or report['binding'] != binding
            or report['config'] != cfg or ledger['report_hash'] != file_hash(root / 'report.json')):
        raise ValueError('training run is incomplete, changed, or from another runtime source')
    checkpoint = (root / report['checkpoint']).resolve()
    if checkpoint.parent != root or file_hash(checkpoint / 'complete.json') != report['checkpoint_manifest_hash']:
        raise ValueError('selected checkpoint changed')
    record = read_record(checkpoint, cfg)
    if record['step'] != report['steps'] or record['round'] != report['round']:
        raise ValueError('checkpoint/report boundary mismatch')
    manifest = json.loads((Path(spec['data_root']) / 'manifest.json').read_text())
    if (manifest['hash'] != cfg['data_hash'] or
            sha256(canonical({k: v for k, v in manifest.items() if k != 'hash'})).hexdigest() != manifest['hash']):
        raise ValueError('prepared data manifest changed')
    count = manifest['splits']['holdout'].get('tokens', manifest['splits']['holdout']['bytes'])
    if count // (cfg['model']['block_size'] + 1) < cfg['evaluation_segments']:
        raise ValueError('holdout is too short for the configured evaluation prefix')
    identity = {'training_run': str(root), 'training_binding': binding,
        'training_report_sha256': ledger['report_hash'], 'checkpoint': checkpoint.name,
        'checkpoint_manifest_sha256': report['checkpoint_manifest_hash'], 'data_hash': cfg['data_hash'],
        'step': record['step'], 'split': 'holdout', 'segments': cfg['evaluation_segments'],
        'target_count': cfg['evaluation_segments'] * cfg['model']['block_size'],
        'quality_target': spec['run']['quality_target'],
        'quality_target_attained': report['quality_target_attained']}
    return identity, spec, cfg, arguments, record


def select(root, protocol, seconds, rss_bytes):
    """Freeze a concrete selection for review; do not evaluate any examples."""
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError('positive finite evaluation seconds required')
    if type(rss_bytes) is not int or rss_bytes <= 0:
        raise ValueError('positive evaluation RSS limit required')
    protocol = Path(protocol).read_bytes()
    if not protocol.strip():
        raise ValueError('a nonempty study protocol is required')
    root = Path(root).resolve()
    with locked(root):
        identity, _, _, _, _ = selected_run(root)
        folder = root / 'holdout'
        if folder.exists():
            raise ValueError('holdout selection already exists; preserve it')
        selection = {'format': 1, 'identity': identity, 'protocol_sha256': sha256(protocol).hexdigest(),
                     'run': {'seconds': seconds, 'rss_bytes': rss_bytes, 'max_sessions': 1}}
        selection['hash'] = sha256(canonical(selection)).hexdigest()
        folder.mkdir()
        (folder / 'protocol.txt').write_bytes(protocol)
        write(folder / 'selection.json', selection)
    return selection


def check_selection(root):
    root = Path(root).resolve()
    selection = json.loads((root / 'holdout/selection.json').read_text())
    if (selection.get('format') != 1 or
            sha256(canonical({k: v for k, v in selection.items() if k != 'hash'})).hexdigest() != selection['hash']
            or file_hash(root / 'holdout/protocol.txt') != selection['protocol_sha256']):
        raise ValueError('holdout selection or protocol changed')
    identity, spec, cfg, arguments, record = selected_run(root)
    if selection['identity'] != identity:
        raise ValueError('selected training artifacts changed')
    return selection, spec, cfg, arguments, record


def launch(root):
    root = Path(root).resolve()
    output = root / 'holdout/attempt'
    if not (root / 'holdout/selection.json').is_file():
        raise ValueError('select the completed checkpoint before evaluating holdout')
    with locked(root), locked(output):
        if (output / 'ledger.json').exists():
            raise ValueError('holdout attempt already consumed; no retry or resume')
        started = time.monotonic()
        selection, spec, cfg, _, _ = check_selection(root)
        verified = verify_data(spec['data_root'], cfg['dataset'])
        if verified['manifest']['hash'] != cfg['data_hash']:
            raise ValueError('selected corpus changed')
        verification_seconds = time.monotonic() - started
        job = {'selection_hash': selection['hash'], 'run': selection['run']}
        remaining, _ = reserve(output, job, selection['hash'])
        command = [sys.executable, '-m', 'osp_gpu.final_evaluation', '_child', '--run', str(root)]
        try:
            write(output / 'data-verification.json', {'receipt': verified, 'seconds': verification_seconds})
            result = supervise(command, output / 'session-1.log', remaining, selection['run']['rss_bytes'])
        except BaseException:
            finish(output, {'elapsed_seconds': remaining, 'reason': 'supervisor_exception'}, 'failed')
            raise
        path = output / 'report.json'
        report = json.loads(path.read_text()) if path.exists() else {}
        status = 'complete' if result['exit_code'] == 0 and result['reason'] is None and report.get('status') == 'complete' else 'failed'
        if status == 'failed':
            report.update(status='failed', supervisor=result, communication_is_lower_bound=True)
            write(path, report)
        finish(output, result, status)
    return {'status': status, 'output': str(output), **result}


def run_child(root):
    root = Path(root).resolve()
    output = root / 'holdout/attempt'
    # Reject an unreserved invocation before it can alter any evaluation record.
    selection, spec, cfg, arguments, record = check_selection(root)
    ledger = json.loads((output / 'ledger.json').read_text())
    if (ledger.get('format') != 4 or ledger['status'] != 'running' or ledger['binding'] != selection['hash']
            or ledger['spec'] != {'selection_hash': selection['hash'], 'run': selection['run']}
            or len(ledger['sessions']) != 1 or ledger['sessions'][0]['supervisor_pid'] != os.getppid()):
        raise ValueError('holdout child requires its parent-owned one-attempt reservation')
    report = {'status': 'running', 'communication_is_lower_bound': True}
    try:
        verification = json.loads((output / 'data-verification.json').read_text())
        check_verification(spec['data_root'], verification['receipt'])
        report.update(selection=selection, data_verification_seconds=verification['seconds'])
        with ProcessTraining(**arguments, run_id=selection['hash'], data_root=spec['data_root'],
                concurrent=spec['execution']['concurrent'], timeout=spec['execution']['timeout'],
                checkpoint=root / selection['identity']['checkpoint'], verified_data=verification['receipt']) as train:
            if train.cfg != cfg:
                raise ValueError('evaluation runtime configuration changed')
            value = train.evaluate('holdout')
            inspected = train.inspect(include_state=True)
            if (train.step != record['step'] or train.state_hash(inspected) != record['state_hash']
                    or value['target_count'] != selection['identity']['target_count']):
                raise ValueError('evaluation changed training state or used a different prefix')
            check_verification(spec['data_root'], verification['receipt'])
            value['estimated_evaluation_flops'] = evaluation_flops(cfg, value['target_count'])
            report.update(metrics=value, state_unchanged=True, communication=communication(train, inspected),
                resources={name: info['profile'] for name, info in inspected.items()},
                accounting_scope='Final evaluation only; excludes process bootstrap and shutdown. NCCL operands are not wire bytes.')
        report.update(status='complete', communication_is_lower_bound=False)
        write(output / 'report.json', report)
    except BaseException as exc:
        report.update(status='failed', reason=str(exc), communication_is_lower_bound=True)
        write(output / 'report.json', report)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('select', 'run', '_child'))
    parser.add_argument('--run', type=Path, required=True, dest='root')
    parser.add_argument('--protocol', type=Path)
    parser.add_argument('--seconds', type=float)
    parser.add_argument('--rss-bytes', type=int)
    args = parser.parse_args()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    if args.command == 'select':
        if not args.protocol or args.seconds is None or args.rss_bytes is None:
            parser.error('select requires --protocol, --seconds, and --rss-bytes')
        print(json.dumps(select(args.root, args.protocol, args.seconds, args.rss_bytes), indent=2))
    elif args.command == 'run':
        result = launch(args.root)
        print(json.dumps(result, indent=2))
        if result['status'] != 'complete':
            raise SystemExit(1)
    else:
        run_child(args.root)


if __name__ == '__main__':
    main()

"""Verify completed R/D50/C50 artifacts without loading a model or checkpoint tensors.

Run on the GPU server, where the complete checkpoint files are retained:
python -m osp_gpu.scripts.verify_preliminary --root /workspace/osp-runs --output /workspace/osp-verification.json
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import subprocess


def digest(path):
    value = sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def verify(root, source_revision=None):
    source = Path(__file__).resolve().parents[1]
    if source_revision is not None:
        if not re.fullmatch(r'[0-9a-f]{7,40}', source_revision):
            raise ValueError('source revision must be a Git commit hash')
        source_revision = subprocess.check_output(
            ['git', 'rev-parse', '--verify', source_revision + '^{commit}'], cwd=source, text=True).strip()
    source_hashes = {}
    reports, results = {}, {}
    for arm in ('r', 'd50', 'c50'):
        folder = root / arm
        report = json.loads((folder / 'report.json').read_text())
        ledger = json.loads((folder / 'ledger.json').read_text())
        spec = json.loads((folder / 'run.json').read_text())
        cfg = report['config']
        if report['status'] != 'complete' or ledger['status'] != 'complete':
            raise ValueError(f'{arm}: run did not complete')
        if ledger['report_hash'] != digest(folder / 'report.json') or ledger['binding'] != report['binding']:
            raise ValueError(f'{arm}: ledger/report identity mismatch')
        if report['communication_is_lower_bound'] or ledger['seconds'] > spec['run']['seconds']:
            raise ValueError(f'{arm}: incomplete accounting or exceeded allocation')
        if report['steps'] != spec['run']['steps'] or report['round'] * cfg['H'] != report['steps']:
            raise ValueError(f'{arm}: wrong stopping boundary')
        checkpoint = folder / report['checkpoint']
        if digest(checkpoint / 'complete.json') != report['checkpoint_manifest_hash']:
            raise ValueError(f'{arm}: checkpoint manifest mismatch')
        record = json.loads((checkpoint / 'complete.json').read_text())
        if record['config'] != cfg or record['step'] != report['steps']:
            raise ValueError(f'{arm}: checkpoint configuration mismatch')
        expected_files = {f'worker-{rank}.pt' for rank in range(cfg['num_workers'])}
        if set(record['files']) != expected_files:
            raise ValueError(f'{arm}: incomplete checkpoint')
        for name, info in record['files'].items():
            path = checkpoint / name
            if path.stat().st_size != info['bytes'] or digest(path) != info['hash']:
                raise ValueError(f'{arm}: checkpoint file mismatch: {name}')
        for name, expected in cfg['runtime_source']['sources'].items():
            if not re.fullmatch(r'[a-z_]+\.py', name):
                raise ValueError('invalid recorded runtime source name')
            if name not in source_hashes:
                source_hashes[name] = (digest(source / name) if source_revision is None else sha256(
                    subprocess.check_output(['git', 'show', f'{source_revision}:osp_gpu/{name}'], cwd=source)).hexdigest())
            if source_hashes[name] != expected:
                raise ValueError(f'{arm}: runtime source changed: {name}')
        if cfg['transport'] != 'nccl' or cfg['gradient_backend'] != ('ddp' if arm == 'r' else 'manual'):
            raise ValueError(f'{arm}: unexpected execution backend')
        targets = report['steps'] * cfg['num_workers'] * cfg['batch_size'] * cfg['model']['block_size']
        if report['training_targets'] != targets:
            raise ValueError(f'{arm}: target accounting mismatch')
        operand_bytes = 4 * report['round'] * sum(
            math.prod(cfg['shapes'][name]) * len(holders)
            for name, holders in cfg['holders'].items() if len(holders) > 1)
        if not cfg['local_updates']:
            operand_bytes += 8 * cfg['num_workers'] * report['steps']  # unique norm scalar
        monitor_bytes = 0
        if cfg.get('parallel_monitor'):
            monitor_bytes = cfg['nccl_monitor_operand_bytes_per_evaluation'] * len(report['evaluations'])
        comm = report['communication']
        if (comm.get('nccl_monitor_operand_bytes', 0) != monitor_bytes
                or comm.get('nccl_training_operand_bytes', operand_bytes) != operand_bytes
                or comm['nccl_collective_operand_bytes'] != operand_bytes + monitor_bytes):
            raise ValueError(f'{arm}: collective operand accounting mismatch')
        snapshots = 0 if cfg.get('parallel_monitor') or cfg.get('ddp_monitor') else len(report['evaluations'])
        if comm['payload_by_category'].get('snapshot_evaluation', 0) != 4 * cfg['P'] * snapshots:
            raise ValueError(f'{arm}: snapshot payload accounting mismatch')
        if not all(math.isfinite(e['loss']) and e['target_unit'] == 'token' for e in report['evaluations']):
            raise ValueError(f'{arm}: invalid evaluation')
        reports[arm] = report
        results[arm] = {'steps': report['steps'], 'checkpoint': str(checkpoint),
                        'checkpoint_files_verified': sorted(expected_files),
                        'collective_operand_bytes_verified': operand_bytes + monitor_bytes,
                        'training_targets_verified': targets, 'elapsed_seconds': ledger['seconds']}
    common = ('model', 'data_hash', 'seed', 'batch_size', 'microbatch_size', 'optimizer',
              'lr', 'lr_schedule', 'precision', 'attention_backend', 'devices', 'runtime_source',
              'evaluation_segments', 'evaluation_batch_size')
    for key in common:
        if any(report['config'][key] != reports['r']['config'][key] for report in reports.values()):
            raise ValueError('comparison mismatch: ' + key)
    initial = [report['evaluations'][0]['loss'] for report in reports.values()]
    if len(set(initial)) != 1:
        raise ValueError('initial full-model evaluations disagree')
    return {'status': 'passed', 'source_revision': source_revision or 'working tree',
            'common_fields_verified': list(common), 'runs': results,
            'initial_full_model_loss': initial[0],
            'scope': 'Artifact integrity and accounting; not a quality or physical-bandwidth pass.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source-revision', help='verify historical source bytes from this Git commit; execute no historical code')
    args = parser.parse_args()
    result = verify(args.root, args.source_revision)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))

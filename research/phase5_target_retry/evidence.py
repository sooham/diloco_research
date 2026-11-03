"""Integrity checks for the separate retry and its immutable historical inputs."""
import argparse
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
ORIGINAL = ROOT/'research/phase5_target'
spec = importlib.util.spec_from_file_location('target_evidence', ORIGINAL/'evidence.py')
original_helper = importlib.util.module_from_spec(spec); spec.loader.exec_module(original_helper)
digest, retained = original_helper.digest, original_helper.retained


def history(frozen, local):
    for relative, expected in frozen['history_sha256'].items():
        if digest(ORIGINAL/relative) != expected: raise ValueError('historical record changed: '+relative)
    for relative, expected in frozen['original_reports'].items():
        if digest(ORIGINAL/'results'/relative) != expected: raise ValueError('historical report changed: '+relative)
    old = original_helper.build(local)
    if old != json.loads((ORIGINAL/'evidence_index.json').read_text()):
        raise ValueError('original target-study evidence differs')
    return {'artifacts': len(old['artifacts']), 'attempts': len(old['attempts']),
            'index_sha256': digest(ORIGINAL/'evidence_index.json')}


def build(local=False):
    frozen = json.loads((HERE/'freeze.json').read_text()); freeze_hash = digest(HERE/'freeze.json')
    for name, key in (('retry.py', 'wrapper_sha256'), ('analysis.py', 'analysis_source_sha256'),
                      ('PROPOSAL.md', 'proposal_sha256')):
        if digest(HERE/name) != frozen[key]: raise ValueError('frozen retry source changed: '+name)
    history(frozen, local)
    paths = sorted((HERE/'results').glob('*.json'))
    paths += [HERE/name for name in ('PROPOSAL.md', 'retry.py', 'analysis.py', 'test_retry.py',
              'freeze.json', 'preflight.json', 'test_gate.json', 'analysis.json', 'evidence.py', 'review_checks.py')
              if (HERE/name).exists()]
    records = {str(p.relative_to(ROOT)): {'bytes': p.stat().st_size, 'sha256': digest(p)} for p in paths}
    gate = json.loads((HERE/'test_gate.json').read_text())
    if gate['freeze_sha256'] != freeze_hash: raise ValueError('test gate/freeze mismatch')
    manifest = ROOT/'.phase5/data/test_manifest.json'
    if digest(manifest) != frozen['seen_test_manifest_sha256']: raise ValueError('seen-test manifest changed')
    attempts = []
    for path in sorted((HERE/'results').glob('*.json')):
        report = json.loads(path.read_text()); checkpoint = report.get('last_checkpoint')
        if report['runtime_source'] != frozen['runtime_source'] or report['freeze_sha256'] != freeze_hash:
            raise ValueError('retry report/freeze differs')
        if report['config'] != frozen['config']: raise ValueError('retry configuration differs')
        row = {'id': report['id'], 'status': report['status'], 'target_status': report['target_status'],
               'source_hashes': report['runtime_source']['sources'], 'wrapper_sha256': frozen['wrapper_sha256'],
               'round_log_sha256': report['round_log_sha256'], 'checkpoint': checkpoint,
               'test_status': report.get('test_status')}
        out = ROOT/'.phase5_target/runs'/row['id']
        retained(row, out, local, True)
        if local and digest(out/'retry_wrapper.py') != frozen['wrapper_sha256']:
            raise ValueError('retained wrapper differs')
        if report.get('test_status'):
            selected = {'id': row['id'], 'step': checkpoint['step'], 'checkpoint': checkpoint['path'],
                        'state_hash': checkpoint['state_hash'], 'target_attained': report['target_status'] == 'attained'}
            if selected not in gate['selected_endpoints']: raise ValueError('test differs from selected checkpoint')
        if 'test' in report and report['test']['test_manifest'] != json.loads(manifest.read_text()):
            raise ValueError('test manifest differs')
        attempts.append(row)
    return {'version': 1, 'artifacts': records, 'attempts': attempts,
            'limits': 'Integrity only. Mutable retry ledger and interpretation documents excluded; original target-study records are checked unchanged.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--write', action='store_true')
    parser.add_argument('--local', action='store_true'); parser.add_argument('--historical', action='store_true')
    args = parser.parse_args(); result = build(args.local); path = HERE/'evidence_index.json'
    if args.write: path.write_text(json.dumps(result, indent=2, sort_keys=True)+'\n')
    elif json.loads(path.read_text()) != result: raise SystemExit('evidence differs; inspect before rewriting')
    old = original_helper.historical(json.loads((ORIGINAL/'freeze.json').read_text())) if args.historical else None
    print(json.dumps({'artifacts': len(result['artifacts']), 'attempts': len(result['attempts']),
                      'local_checked': args.local, 'target_history': 'unchanged', 'earlier_history': old}))

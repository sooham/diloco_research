"""Check this study's retained evidence and both immutable historical packages."""
import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('historical_evidence', ROOT/'research/phase5_flops/evidence.py')
historical_helper = importlib.util.module_from_spec(spec); spec.loader.exec_module(historical_helper)
digest, retained = historical_helper.digest, historical_helper.retained


def historical(frozen):
    for relative, expected in frozen['history_sha256'].items():
        if digest(ROOT/relative) != expected: raise ValueError('historical index/ledger changed: '+relative)
    original = historical_helper.historical()
    directory = ROOT/'research/phase5_flops'; index = json.loads((directory/'evidence_index.json').read_text())
    for relative, expected in index['artifacts'].items():
        path = ROOT/relative
        if digest(path) != expected['sha256'] or path.stat().st_size != expected['bytes']:
            raise ValueError('matched-compute historical artifact changed: '+relative)
    for row in index['attempts']: retained(row, ROOT/'.phase5_flops/runs'/row['id'], True, False)
    return {'original': original, 'matched_compute': {'artifacts': len(index['artifacts']), 'attempts': len(index['attempts']),
            'saved_source_verified': True, 'index_sha256': digest(directory/'evidence_index.json')}}


def build(local=False):
    frozen = json.loads((HERE/'freeze.json').read_text()); freeze_hash = digest(HERE/'freeze.json')
    paths = sorted((HERE/'results').glob('*.json'))
    paths += [HERE/name for name in ('PROPOSAL.md', 'freeze.json', 'test_gate.json', 'analysis.json', 'review_checks.py', 'evidence.py', 'plot_results.py')
              if (HERE/name).exists()]
    paths += sorted(p for p in (HERE/'figures').glob('*') if p.is_file())
    paths += [ROOT/'research/phase5'/name for name in ('plotting.lock', 'plotting-requirements.txt')]
    paths += [ROOT/'research/phase4'/name for name in ('quality_target.json', 'requirements.lock', 'data_manifest.json')]
    records = {str(p.relative_to(ROOT)): {'bytes': p.stat().st_size, 'sha256': digest(p)} for p in paths}
    gate = json.loads((HERE/'test_gate.json').read_text()) if (HERE/'test_gate.json').exists() else None
    if gate and gate['freeze_sha256'] != freeze_hash: raise ValueError('test gate/freeze mismatch')
    manifest = ROOT/'.phase5/data/test_manifest.json'
    if digest(manifest) != frozen['seen_test_manifest_sha256']: raise ValueError('seen-test manifest changed')
    for relative, expected in frozen['history_sha256'].items():
        if digest(ROOT/relative) != expected: raise ValueError('historical ledger/index changed')
    attempts = []
    for path in sorted((HERE/'results').glob('*.json')):
        report = json.loads(path.read_text()); checkpoint = report.get('last_checkpoint')
        row = {'id': report['id'], 'status': report['status'], 'target_status': report['target_status'],
               'source_hashes': report['runtime_source']['sources'] if report.get('runtime_source') else {},
               'round_log_sha256': report.get('round_log_sha256'), 'checkpoint': checkpoint, 'test_status': report.get('test_status'),
               'unobserved_hard_interruption': report.get('unobserved_hard_interruption', False)}
        if row['unobserved_hard_interruption']:
            if report['status'] != 'failed' or report.get('accounting_complete') or report['evaluations'] or checkpoint:
                raise ValueError('unobserved failure cannot claim measured evidence')
        else:
            if report['runtime_source'] != frozen['runtime_source'] or report['freeze_sha256'] != freeze_hash:
                raise ValueError('report/freeze differs')
            retained(row, ROOT/'.phase5_target/runs'/row['id'], local, True)
        if report.get('test_status'):
            selected = {'id': row['id'], 'step': checkpoint['step'], 'checkpoint': checkpoint['path'],
                        'state_hash': checkpoint['state_hash'], 'target_attained': report['target_status'] == 'attained'}
            if not gate or selected not in gate['selected_endpoints']: raise ValueError('test checkpoint differs from gate')
        if 'test' in report and report['test']['test_manifest'] != json.loads(manifest.read_text()):
            raise ValueError('test manifest differs')
        attempts.append(row)
    return {'version': 1, 'artifacts': records, 'attempts': attempts,
            'limits': 'Integrity only. Mutable new ledger and interpretation documents excluded. Historical packages verified against retained historical source, never current code.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--write', action='store_true')
    parser.add_argument('--local', action='store_true'); parser.add_argument('--historical', action='store_true')
    args = parser.parse_args(); result = build(args.local); path = HERE/'evidence_index.json'
    if args.write: path.write_text(json.dumps(result, indent=2, sort_keys=True)+'\n')
    elif json.loads(path.read_text()) != result: raise SystemExit('evidence differs; inspect before rewriting')
    old = historical(json.loads((HERE/'freeze.json').read_text())) if args.historical else None
    print(json.dumps({'artifacts': len(result['artifacts']), 'attempts': len(result['attempts']), 'local_checked': args.local, 'historical': old}))

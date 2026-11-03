"""Verify new evidence and immutable historical artifacts without loading models."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def digest(path):
    h = sha256()
    with path.open('rb') as handle:
        while chunk := handle.read(1024*1024): h.update(chunk)
    return h.hexdigest()


def retained(row, out, local, current):
    for relative, expected in row['source_hashes'].items():
        if current and digest(ROOT/relative) != expected: raise ValueError('current source mismatch: '+relative)
        if local and digest(out/'source'/relative) != expected: raise ValueError('saved source mismatch: '+str(out/relative))
    if not local: return
    if row.get('round_log_sha256') and digest(out/'rounds.jsonl') != row['round_log_sha256']:
        raise ValueError('round log mismatch: '+row['id'])
    if row.get('checkpoint'):
        checkpoint = ROOT/row['checkpoint']['path']; record = json.loads((checkpoint/'complete.json').read_text())
        if record['state_hash'] != row['checkpoint']['state_hash'] or record['step'] != row['checkpoint']['step']:
            raise ValueError('checkpoint/report mismatch: '+row['id'])
        if record['config']['runtime_source']['sources'] != row['source_hashes']:
            raise ValueError('checkpoint source mismatch: '+row['id'])
        for name, item in record['files'].items():
            if digest(checkpoint/name) != item['hash']: raise ValueError('checkpoint file mismatch: '+name)


def historical():
    """Old runtime is verified against its saved source, never against new code."""
    original = ROOT/'research/phase5'; index = json.loads((original/'evidence_index.json').read_text())
    for relative, expected in index['artifacts'].items():
        path = ROOT/relative
        if digest(path) != expected['sha256'] or path.stat().st_size != expected['bytes']:
            raise ValueError('original artifact changed: '+relative)
    for row in index['attempts']:
        out = ROOT/'.phase5/runs'/row['id']; retained(row, out, True, False)
        report = json.loads((original/'results'/(row['id']+'.json')).read_text())
        for endpoint in report.get('inspection', {}).values():
            for label, info in endpoint.get('profile', {}).items():
                if digest(out/'profiles'/(label+'.json')) != info['trace_sha256']: raise ValueError('historical profile mismatch')
    return {'artifacts': len(index['artifacts']), 'attempts': len(index['attempts']),
            'original_index_sha256': digest(original/'evidence_index.json'), 'saved_source_verified': True}


def build(local=False):
    paths = sorted((HERE/'results').glob('*.json'))
    paths += [HERE/name for name in ('freeze.json', 'test_gate.json', 'analysis.json', 'endpoint_summary.json',
                                    'review_checks.py', 'plot_results.py', 'evidence.py')]
    paths += sorted(p for p in (HERE/'figures').glob('*') if p.is_file())
    paths += [ROOT/'research/phase5'/name for name in ('FLOP_MATCHED_PROPOSAL.md', 'plotting.lock', 'plotting-requirements.txt')]
    paths += [ROOT/'research/phase4'/name for name in ('quality_target.json', 'requirements.lock', 'data_manifest.json')]
    frozen = json.loads((HERE/'freeze.json').read_text())
    paths += [ROOT/r['path'] for r in frozen['baseline_files']]
    records = {str(p.relative_to(ROOT)): {'bytes': p.stat().st_size, 'sha256': digest(p)} for p in paths}
    attempts = []
    gate = json.loads((HERE/'test_gate.json').read_text())
    if gate['freeze_sha256'] != digest(HERE/'freeze.json'): raise ValueError('gate/freeze mismatch')
    if digest(ROOT/'.phase5/data/test_manifest.json') != frozen['seen_test_manifest_sha256']:
        raise ValueError('seen-test manifest changed')
    for path in sorted((HERE/'results').glob('*.json')):
        report = json.loads(path.read_text()); checkpoint = report.get('last_checkpoint')
        row = {'id': report['id'], 'status': report['status'], 'source_hashes': report['runtime_source']['sources'],
               'round_log_sha256': report.get('round_log_sha256'), 'checkpoint': checkpoint,
               'test_status': report.get('test_status')}
        if report['runtime_source'] != frozen['runtime_source'] or report['freeze_sha256'] != digest(HERE/'freeze.json'):
            raise ValueError('report/freeze differs')
        retained(row, ROOT/'.phase5_flops/runs'/row['id'], local, True)
        selected = {'id': row['id'], 'step': checkpoint['step'], 'checkpoint': checkpoint['path'], 'state_hash': checkpoint['state_hash']}
        if selected not in gate['selected_endpoints']: raise ValueError('test checkpoint differs from gate')
        if report['test']['test_manifest'] != json.loads((ROOT/'.phase5/data/test_manifest.json').read_text()):
            raise ValueError('test manifest mismatch')
        attempts.append(row)
    return {'version': 1, 'artifacts': records, 'attempts': attempts,
            'limits': 'Integrity only; original evidence is separate and unmodified. Mutable ledger and interpretation documents excluded.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--write', action='store_true')
    parser.add_argument('--local', action='store_true'); parser.add_argument('--historical', action='store_true')
    args = parser.parse_args(); result = build(args.local); path = HERE/'evidence_index.json'
    if args.write: path.write_text(json.dumps(result, indent=2, sort_keys=True)+'\n')
    elif json.loads(path.read_text()) != result: raise SystemExit('evidence index differs; inspect before rewriting')
    old = historical() if args.historical else None
    print(json.dumps({'artifacts': len(result['artifacts']), 'attempts': len(result['attempts']),
                      'local_checked': args.local, 'historical': old}))

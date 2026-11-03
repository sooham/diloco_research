"""Compact Phase 5 evidence hashes; --local also checks retained large artifacts."""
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


def build(local=False):
    paths = sorted((HERE/'results').glob('*.json'))
    paths += [HERE/name for name in ('implementation_gate.json', 'freeze.json', 'test_gate.json', 'analysis.json', 'test_manifest.json',
                                    'plot_results.py', 'plotting.lock', 'plotting-requirements.txt', 'review_checks.py', 'evidence.py') if (HERE/name).exists()]
    paths += sorted(HERE.glob('*.svg'))
    paths += sorted(path for path in (HERE/'figures').glob('*') if path.is_file())
    paths += [ROOT/'research/phase4'/name for name in ('quality_target.json', 'selection.json', 'data_manifest.json', 'requirements.lock')]
    records = {str(path.relative_to(ROOT)): {'bytes': path.stat().st_size, 'sha256': digest(path)} for path in paths}
    attempts = []
    for report_path in sorted((HERE/'results').glob('*.json')):
        report = json.loads(report_path.read_text()); attempt = report['id']; out = ROOT/'.phase5/runs'/attempt
        row = {'id': attempt, 'status': report['status'], 'source_hashes': report['runtime_source']['sources'],
               'round_log_sha256': report.get('round_log_sha256'), 'checkpoint': report.get('last_checkpoint'),
               'test_status': report.get('test_status', 'not evaluated')}
        for relative, expected in row['source_hashes'].items():
            if digest(ROOT/relative) != expected: raise ValueError('current source differs from frozen run: '+relative)
            if local and digest(out/'source'/relative) != expected: raise ValueError('saved source mismatch: '+attempt+'/'+relative)
        if local:
            if row['round_log_sha256'] and digest(out/'rounds.jsonl') != row['round_log_sha256']: raise ValueError('round log mismatch: '+attempt)
            if row['checkpoint']:
                checkpoint = ROOT/row['checkpoint']['path']; record = json.loads((checkpoint/'complete.json').read_text())
                if record['state_hash'] != row['checkpoint']['state_hash'] or record['step'] != row['checkpoint']['step']: raise ValueError('checkpoint/report mismatch: '+attempt)
                if record['config']['runtime_source'] != report['runtime_source']: raise ValueError('checkpoint provenance mismatch: '+attempt)
                for name, item in record['files'].items():
                    if digest(checkpoint/name) != item['hash']: raise ValueError('worker file mismatch: '+attempt+'/'+name)
            for endpoint, item in report.get('inspection', {}).items():
                for label, profile in item.get('profile', {}).items():
                    if digest(out/'profiles'/f'{label}.json') != profile['trace_sha256']: raise ValueError('native profile mismatch: '+label)
        attempts.append(row)
    return {'version': 1, 'artifacts': records, 'attempts': attempts,
            'limits': 'Integrity check only; does not substitute for numerical tests or independent analysis. Mutable ledger, README and review text excluded.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--write', action='store_true'); parser.add_argument('--local', action='store_true')
    args = parser.parse_args(); result = build(args.local); path = HERE/'evidence_index.json'
    if args.write: path.write_text(json.dumps(result, indent=2, sort_keys=True)+'\n')
    elif json.loads(path.read_text()) != result: raise SystemExit('evidence index differs; inspect before --write')
    print(json.dumps({'artifacts': len(result['artifacts']), 'attempts': len(result['attempts']), 'local_checked': args.local}))

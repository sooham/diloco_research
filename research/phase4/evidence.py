"""Generate/verify immutable Phase 4 evidence hashes; no torch or dataset reads.

python3 research/phase4/evidence.py --write
python3 research/phase4/evidence.py [--local]

Without --local, only committed artifacts are required. With --local, also
verify ignored step logs, exact source snapshots and all retained checkpoints.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FOLDER = ROOT / 'research/phase4'
INDEX = FOLDER / 'evidence_index.json'
CALIBRATION_CODE_REVISION = 'fe97f9d844109d251d6b0d28ec4b4d6710fe0670'


def file_hash(path):
    digest = sha256()
    with path.open('rb') as file:
        while block := file.read(1024 * 1024): digest.update(block)
    return digest.hexdigest()


def value_hash(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def generate():
    result = {'format': 1, 'calibration_code_revision': CALIBRATION_CODE_REVISION,
              'public_files': {}, 'attempts': {}}
    paths = sorted((FOLDER / 'results').glob('*.json'))
    paths += [FOLDER / name for name in ('data_manifest.json', 'selection.json', 'quality_target.json', 'requirements.lock')]
    for path in paths: result['public_files'][str(path.relative_to(ROOT))] = file_hash(path)
    for path in sorted((FOLDER / 'results').glob('*.json')):
        report = json.loads(path.read_text())
        if report['status'] != 'complete': raise ValueError('unfinished attempt: ' + report['id'])
        checkpoint = ROOT / report['last_checkpoint']['path']
        row = {'config_sha256': value_hash(report['config']), 'manifest_sha256': value_hash(report['manifest']),
               'runtime_source_sha256': value_hash(report['runtime_source']),
               'checkpoint_complete': {'path': str((checkpoint / 'complete.json').relative_to(ROOT)),
                                       'sha256': file_hash(checkpoint / 'complete.json')},
               'step_log': report['step_log'], 'state_hash': report['last_checkpoint']['state_hash']}
        result['attempts'][report['id']] = row
    INDEX.write_text(json.dumps(result, indent=2, sort_keys=True)+'\n')
    return result


def verify(local):
    index = json.loads(INDEX.read_text())
    for name, digest in index['public_files'].items():
        if file_hash(ROOT / name) != digest: raise ValueError('public artifact hash mismatch: ' + name)
    for attempt, row in index['attempts'].items():
        report = json.loads((FOLDER / 'results' / (attempt + '.json')).read_text())
        for key in ('config', 'manifest', 'runtime_source'):
            if value_hash(report[key]) != row[key + '_sha256']: raise ValueError('metadata hash mismatch: ' + attempt)
        if not local: continue
        for key in ('checkpoint_complete', 'step_log'):
            item = row[key]
            if file_hash(ROOT / item['path']) != item['sha256']: raise ValueError('local artifact mismatch: ' + item['path'])
        complete = ROOT / row['checkpoint_complete']['path']
        record = json.loads(complete.read_text())
        for name, digest in record['files'].items():
            if file_hash(complete.parent / name) != digest: raise ValueError('worker checkpoint mismatch: ' + attempt + '/' + name)
        for name, digest in report['runtime_source']['sources'].items():
            path = ROOT / '.phase4/runs' / attempt / 'source' / name
            if file_hash(path) != digest: raise ValueError('source snapshot mismatch: ' + str(path))
    return {'verified_public_files': len(index['public_files']), 'attempts': len(index['attempts']), 'local_artifacts_verified': local}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--write', action='store_true'); parser.add_argument('--local', action='store_true')
    args = parser.parse_args()
    if args.write: generate()
    print(json.dumps(verify(args.local)))

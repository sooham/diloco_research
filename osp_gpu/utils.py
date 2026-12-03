"""Canonical metadata, atomic records, and source identity for this package only."""
from hashlib import sha256
import json
import os
from pathlib import Path
import platform


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def file_hash(path):
    digest = sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('wb') as handle:
        handle.write(canonical(value))
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def provenance():
    import torch
    root = Path(__file__).resolve().parent
    return {'python': platform.python_version(), 'torch': str(torch.__version__),
            'torch_git': torch.version.git_version, 'cuda': torch.version.cuda,
            'platform': platform.platform(),
            'dependency_lock_sha256': file_hash(root / 'requirements.cuda.lock'),
            'sources': {p.name: file_hash(p) for p in sorted(root.glob('*.py'))}}


def tensor_hash(tensor):
    return sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()

"""Frozen tiny-array ownership and named initialization; no model construction."""
from array import array
from dataclasses import dataclass, field
from hashlib import sha256
import json
from math import prod
import random
from pathlib import Path


# Included in every manifest hash. All messages use the same exact header keys.
SCHEMA = {
    'version': 1, 'prefix': 'uint64-be', 'payload': 'float32-le',
    'header': ['run_id', 'manifest_hash', 'round', 'phase', 'component_id',
               'chunk_id', 'sender_id', 'recipient_id', 'holder_count', 'shape',
               'dtype', 'payload_length', 'payload_hash', 'metadata'],
    'controls': {'INIT': ['hashes'], 'ACK': ['message_hash'],
                 'PREPARED': ['hashes'], 'COMMIT': ['candidates'],
                 'INSTALLED': ['hashes'], 'RELEASE': ['candidates', 'workers'],
                 'SNAPSHOT_REQUEST': ['release_hash', 'component'], 'EVALUATION_DONE': ['release_hash']},
}


def source_hash():
    return digest({p.name: sha256(p.read_bytes()).hexdigest()
                   for p in sorted(Path(__file__).parent.glob('*.py'))})


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True,
                      allow_nan=False).encode('utf-8')


def digest(value):
    return sha256(canonical(value)).hexdigest()


@dataclass(frozen=True)
class Tensor:
    name: str
    shape: tuple
    holders: tuple
    initializer: str = 'normal'

    @property
    def size(self):
        return prod(self.shape)


def cyclic_holders(block, coverage=0.5):
    if block not in range(6) or coverage not in (0.5, 0.75, 1):
        raise ValueError('only six-block C=1/2, C=3/4 and coverage-one masks exist')
    if block in (0, 5):
        return (0, 1, 2, 3)
    width = {0.5: 2, 0.75: 3, 1: 4}[coverage]
    return tuple(i for i in range(4) if (block - 1 - i) % 4 < width)


@dataclass(frozen=True)
class Manifest:
    tensors: tuple
    aliases: tuple = ()
    run_id: str = 'phase3'
    seed: int = 7
    data_seed: int = 11
    H: int = 2
    eta: float = 0.7
    mu: float = 0.9
    chunk_bytes: int = 1048576
    code_hash: str = field(default_factory=source_hash)

    def __post_init__(self):
        names = [t.name for t in self.tensors]
        if not names or names != sorted(set(names)):
            raise ValueError('unique tensors must be in global-name order')
        for t in self.tensors:
            if not t.name or not t.shape or any(type(d) is not int or d <= 0 for d in t.shape):
                raise ValueError('invalid name or shape')
            if not t.holders or tuple(sorted(set(t.holders))) != t.holders or any(type(i) is not int or i not in range(4) for i in t.holders):
                raise ValueError('uncovered or invalid holders')
            if t.initializer not in ('normal', 'one', 'zero'):
                raise ValueError('invalid initializer')
        alias_names = [a for a, _ in self.aliases]
        if len(set(alias_names)) != len(alias_names) or any(a in names or target not in names for a, target in self.aliases):
            raise ValueError('aliases must point directly to one canonical tensor')
        if type(self.H) is not int or self.H <= 0 or type(self.chunk_bytes) is not int or not 4 <= self.chunk_bytes <= 1048576 or self.chunk_bytes % 4:
            raise ValueError('invalid H or chunk budget')
        if not self.run_id or not 0 <= self.mu < 1 or not 0 < self.eta <= 1:
            raise ValueError('invalid run or outer settings')
        if type(self.seed) is not int or type(self.data_seed) is not int or not isinstance(self.code_hash, str) or len(self.code_hash) != 64 or any(c not in '0123456789abcdef' for c in self.code_hash):
            raise ValueError('invalid seed or source hash')

    def owned(self, worker):
        return tuple(t for t in self.tensors if worker in t.holders)

    def counts(self):
        p = sum(t.size for t in self.tensors)
        owned = [sum(t.size for t in self.owned(i)) for i in range(4)]
        return {'P': p, 'P_shared': sum(t.size for t in self.tensors if len(t.holders) == 4),
                'P_i': owned, 'q_i': [n / p for n in owned],
                'holders': {t.name: list(t.holders) for t in self.tensors}}

    def to_dict(self):
        return {'tensors': [{'name': t.name, 'shape': list(t.shape), 'holders': list(t.holders),
                             'initializer': t.initializer} for t in self.tensors],
                'aliases': dict(self.aliases),
                'masks': {str(i): [t.name for t in self.owned(i)] for i in range(4)},
                'reducers': {t.name: t.holders[0] for t in self.tensors},
                'dtype': 'float32', 'run_id': self.run_id, 'seed': self.seed,
                'data_seed': self.data_seed, 'H': self.H, 'eta': self.eta, 'mu': self.mu,
                'chunk_bytes': self.chunk_bytes, 'code_hash': self.code_hash, 'schema': SCHEMA,
                'inner': {'betas': [0.9, 0.95], 'epsilon': 1e-8, 'weight_decay': 0.1,
                          'clip_norm': 1.0, 'execution': 'synthetic endpoints only'}}

    @property
    def hash(self):
        return digest(self.to_dict())

    @classmethod
    def from_dict(cls, data):
        kwargs = {k: data[k] for k in ('run_id', 'seed', 'data_seed', 'H', 'eta', 'mu', 'chunk_bytes', 'code_hash')}
        kwargs['aliases'] = tuple(sorted(data['aliases'].items()))
        kwargs['tensors'] = tuple(Tensor(t['name'], tuple(t['shape']), tuple(t['holders']), t['initializer']) for t in data['tensors'])
        result = cls(**kwargs)
        if result.to_dict() != data:
            raise ValueError('incomplete or incompatible manifest')
        return result


def initialize(seed, tensor):
    """CPython Random.gauss(0,.02), fresh SHA-256-derived seed for each name.

    Exact repeatability is pinned to the recorded Python runtime, not promised
    across RNG implementation changes. Initializer roles are explicit metadata.
    """
    rng = random.Random(int.from_bytes(sha256(canonical([seed, tensor.name])).digest(), 'big'))
    return array('f', (rng.gauss(0, .02) if tensor.initializer == 'normal' else
                      float(tensor.initializer == 'one') for _ in range(tensor.size)))

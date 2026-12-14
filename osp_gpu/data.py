"""Context-independent corpora, deterministic worker sampling, and model batches.

Preparation belongs to corpus.py. Here a model's block_size determines how its
prepared ID stream is viewed: each segment supplies T inputs and T next-ID
targets. Memory maps keep the corpus off the Python heap. Optional block shuffling
bounds the size of an in-memory segment permutation for large corpora.
"""
from collections import OrderedDict
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import torch
from .corpus import prepare, validate_data, dataset_config
from .utils import canonical
from .tokenization import storage_dtype
from .token_stream import ShardedSegments
from .data_verification import verify_data, check_verification


def _seed(value):
    return int.from_bytes(sha256(canonical(value)).digest()[:8], 'big')


def synthetic_identity(model, dataset):
    return {'kind': 'seeded residual', 'train_seed': 10001, 'validation_seed': 10002,
            'train': dataset['train_examples'], 'validation': dataset['validation_examples'],
            'input_dim': model['input_dim'], 'output_dim': model['output_dim']}


def data_identity(kind, root, *, model=None, dataset=None, verified=None):
    options = dataset_config(dataset, kind)
    if kind == 'lm':
        return validate_data(root, options, verified=verified)['hash']
    architecture = {'input_dim': 16, 'output_dim': 2, **(model or {})}
    return sha256(canonical(synthetic_identity(architecture, options))).hexdigest()


def validate_capacity(cfg, root, *, verified=None, required_steps=None):
    """Check usable train/evaluation prefixes before launching any processes."""
    if cfg['kind'] == 'lm':
        info = validate_data(root, cfg['dataset'], verified=verified)
        counts = {name: value.get('tokens', value['bytes']) // (cfg['model']['block_size'] + 1)
                  for name, value in info['splits'].items()}
        if counts['monitor'] < cfg['evaluation_segments']:
            raise ValueError('monitor corpus is too short for context/evaluation_segments')
    else:
        counts = {'train': cfg['dataset']['train_examples']}
    if counts['train'] < cfg['num_workers'] * cfg['batch_size']:
        raise ValueError('training corpus cannot supply one complete global batch')
    if required_steps is not None and required_steps > counts['train'] // (cfg['num_workers'] * cfg['batch_size']):
        raise ValueError('planned steps would reuse training data; enlarge the corpus or explicitly allow reuse')


class Stream:
    def __init__(self, kind, seed, root=None, fixed=False, *, model=None, dataset=None,
                 num_workers=4, batch_size=None, evaluation_batch_size=None, shuffle_block_segments=None,
                 verified_data=None):
        self.kind, self.seed, self.fixed = kind, seed, fixed
        self.model = {'block_size': 128, 'input_dim': 16, 'output_dim': 2, **(model or {})}
        self.dataset = dataset_config(dataset, kind)
        self.num_workers = num_workers
        self.batch = (2 if kind == 'lm' else 16) if batch_size is None else batch_size
        self.eval_batch = (16 if kind == 'lm' else 128) if evaluation_batch_size is None else evaluation_batch_size
        for value in (num_workers, self.batch, self.eval_batch):
            if type(value) is not int or value <= 0:
                raise ValueError('worker and batch counts must be positive')
        if shuffle_block_segments is not None and (type(shuffle_block_segments) is not int or shuffle_block_segments <= 0):
            raise ValueError('shuffle_block_segments must be positive or null')
        self.shuffle_block_segments = shuffle_block_segments
        self.permutations, self.block_cache = {}, OrderedDict()
        self.cursor = 0
        self.splits = {}
        if kind == 'lm':
            root = Path(root)
            self.root = root
            self.verified = verify_data(root, self.dataset) if verified_data is None else verified_data
            self.manifest = validate_data(root, self.dataset, verified=self.verified)
            length = self.model['block_size'] + 1
            dtype = np.dtype(storage_dtype(self.dataset))
            for split, info in self.manifest['splits'].items():
                if self.manifest.get('format') == 4:
                    self.splits[split] = ShardedSegments(root, info['files'], dtype, length)
                    continue
                count = info.get('tokens', info['bytes']) // length
                # Empty arrays are useful for an unused, short tune split.
                self.splits[split] = (np.memmap(root / (split + '.bin'), mode='r', dtype=dtype,
                                               shape=(count, length)) if count else np.empty((0, length), dtype=dtype))
            self.n = len(self.splits['train'])
        elif kind == 'residual':
            width, classes = self.model['input_dim'], self.model['output_dim']
            for split, n, seed_value in [('train', self.dataset['train_examples'], 10001),
                                          ('validation', self.dataset['validation_examples'], 10002)]:
                x = torch.randn(n, width, generator=torch.Generator().manual_seed(seed_value))
                if classes == 2:
                    score = x[:, 0].clone()
                    if width > 1: score += .5 * x[:, 1]
                    if width > 2: score -= .25 * x[:, 2]
                    y = (score > 0).long()
                else:
                    teacher = torch.randn(width, classes, generator=torch.Generator().manual_seed(10003))
                    y = (x @ teacher).argmax(-1)
                self.splits[split] = (x, y)
            self.n = self.dataset['train_examples']
            self.manifest = synthetic_identity(self.model, self.dataset)
            self.manifest['hash'] = sha256(canonical(self.manifest)).hexdigest()
        else:
            raise ValueError('unknown data kind')
        if self.n < self.num_workers * self.batch:
            raise ValueError('training data cannot supply one complete global batch')

    @classmethod
    def from_config(cls, cfg, root=None, *, verified_data=None):
        return cls(cfg['kind'], cfg['seed'], root, model=cfg['model'], dataset=cfg['dataset'],
                   num_workers=cfg['num_workers'], batch_size=cfg['batch_size'],
                   evaluation_batch_size=cfg['evaluation_batch_size'], shuffle_block_segments=cfg['shuffle_block_segments'],
                   verified_data=verified_data)

    def _permuted(self, epoch, positions):
        """Full shuffle preserves historical ordering; block shuffle bounds memory."""
        if epoch not in self.permutations:
            generator = torch.Generator().manual_seed(_seed(['data', self.seed, epoch]))
            self.block_cache.clear()
            if self.shuffle_block_segments is None:
                self.permutations = {epoch: torch.randperm(self.n, generator=generator)}
            else:
                size = self.shuffle_block_segments
                blocks = (self.n + size - 1) // size
                order = torch.randperm(blocks, generator=generator).numpy()
                lengths = np.minimum(size, self.n - order * size)
                self.permutations = {epoch: (order, np.cumsum(lengths))}
        if self.shuffle_block_segments is None:
            return self.permutations[epoch][positions]
        order, ends = self.permutations[epoch]
        selected = []
        for position in positions.tolist():
            slot = int(np.searchsorted(ends, position, side='right'))
            block = int(order[slot])
            offset = position - (int(ends[slot - 1]) if slot else 0)
            if block not in self.block_cache:
                generator = torch.Generator().manual_seed(_seed(['data-block', self.seed, epoch, block]))
                length = min(self.shuffle_block_segments, self.n - block * self.shuffle_block_segments)
                self.block_cache[block] = torch.randperm(length, generator=generator)
                if len(self.block_cache) > 2:
                    self.block_cache.popitem(last=False)
            self.block_cache.move_to_end(block)
            selected.append(block * self.shuffle_block_segments + int(self.block_cache[block][offset]))
        return torch.tensor(selected, dtype=torch.long)

    def ids(self, step, worker):
        if type(step) is not int or step < 0 or type(worker) is not int or worker not in range(self.num_workers):
            raise ValueError('invalid step or worker')
        steps_per_epoch = self.n // (self.num_workers * self.batch)
        epoch, offset = divmod(0 if self.fixed else step, steps_per_epoch)
        positions = offset * self.num_workers * self.batch + worker + torch.arange(self.batch) * self.num_workers
        return self._permuted(epoch, positions)

    def next(self):
        batches = [self.batch_for(self.cursor, worker) for worker in range(self.num_workers)]
        self.cursor += 1
        return batches

    def batch_for(self, step, worker):
        idx = self.ids(step, worker)
        if self.kind == 'lm':
            check_verification(self.root, self.verified)
            b = torch.from_numpy(np.array(self.splits['train'][idx.numpy()], copy=True)).long()
            return b[:, :-1], b[:, 1:]
        x, y = self.splits['train']
        return x[idx], y[idx]

    def state(self):
        return {'kind': self.kind, 'seed': self.seed, 'fixed': self.fixed, 'cursor': self.cursor,
                'dataset_hash': self.manifest['hash'], 'model': self.model, 'num_workers': self.num_workers,
                'batch_size': self.batch, 'shuffle_block_segments': self.shuffle_block_segments,
                'dropped_segments_per_epoch': self.n % (self.num_workers * self.batch)}

    def restore(self, state):
        expected = self.state()
        expected['cursor'] = state.get('cursor')
        if expected != state or type(state['cursor']) is not int or state['cursor'] < 0:
            raise ValueError('incompatible data state')
        self.cursor = state['cursor']

    def unique_segments(self, steps):
        return len({int(v) for s in range(steps) for i in range(self.num_workers) for v in self.ids(s, i)})

    def evaluation_batches(self, split, segments=1024, *, start_segment=0):
        if self.kind == 'lm':
            check_verification(self.root, self.verified)
            if split not in ('tune', 'monitor', 'holdout') or split not in self.splits:
                raise ValueError('requested evaluation split is not prepared')
            data = self.splits[split]
            if len(data) < segments:
                raise ValueError('evaluation prefix is too short')
            for start in range(start_segment, segments, self.eval_batch):
                b = torch.from_numpy(np.array(data[start:min(start + self.eval_batch, segments)], copy=True)).long()
                yield b[:, :-1], b[:, 1:]
        else:
            if split == 'fixed':
                x, y = self.splits['train']
                for worker in range(self.num_workers):
                    ids = self.ids(0, worker)
                    yield x[ids], y[ids]
                return
            if split != 'validation':
                raise ValueError('residual evaluation split must be validation or fixed')
            x, y = self.splits['validation']
            for start in range(0, len(y), self.eval_batch):
                yield x[start:start + self.eval_batch], y[start:start + self.eval_batch]

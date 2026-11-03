"""Pinned UTF-8 byte preprocessing and deterministic, indexed common data streams."""
from hashlib import sha256
import json
from pathlib import Path
import time
import urllib.request
import numpy as np
import torch
from .engine import canonical

REVISION = 'b08601e04326c79dfdd32d625aee71d232d685c3'
BASE = f'https://huggingface.co/datasets/Salesforce/wikitext/resolve/{REVISION}/'


def prepare(root):
    """Only train/validation are downloaded. Official test is deliberately absent."""
    import pyarrow.parquet as pq
    start = time.monotonic()
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    manifest = {'dataset': 'Salesforce/wikitext', 'config': 'wikitext-2-raw-v1', 'revision': REVISION,
                'license': ['CC-BY-SA-3.0', 'GFDL'], 'attribution': 'WikiText: Stephen Merity, Caiming Xiong, James Bradbury, Richard Socher; Wikipedia contributors',
                'preprocessing': 'join rows with one newline, UTF-8, validation midpoint row split before joining; segments129 stride129; targets128',
                'test': 'not downloaded or evaluated', 'files': {}, 'splits': {}}
    rows = {}
    for split in ('train', 'validation'):
        name = f'wikitext-2-raw-v1/{split}-00000-of-00001.parquet'
        path = root / (split + '.parquet')
        if not path.exists():
            temporary = path.with_suffix('.partial')
            with urllib.request.urlopen(BASE + name, timeout=60) as response, temporary.open('wb') as out:
                while chunk := response.read(1024 * 1024): out.write(chunk)
            pq.read_metadata(temporary)  # reject incomplete downloads before publishing cache
            temporary.replace(path)
        manifest['files'][split] = {'url': BASE + name, 'sha256': sha256(path.read_bytes()).hexdigest(), 'bytes': path.stat().st_size}
        rows[split] = pq.read_table(path, columns=['text'])['text'].to_pylist()
    midpoint = len(rows['validation']) // 2
    partitions = {'train': rows['train'], 'tune': rows['validation'][:midpoint], 'monitor': rows['validation'][midpoint:]}
    manifest['validation_midpoint_row'] = midpoint
    for split, values in partitions.items():
        raw = '\n'.join(values).encode('utf-8')
        (root / (split + '.bin')).write_bytes(raw)
        manifest['splits'][split] = {'rows': len(values), 'bytes': len(raw), 'sha256': sha256(raw).hexdigest(),
                                     'segments': len(raw) // 129, 'discarded_bytes': len(raw) % 129,
                                     'evaluation_target_bytes': 131072 if split != 'train' else None}
    manifest['hash'] = sha256(canonical(manifest)).hexdigest()
    (root / 'manifest.json').write_bytes(canonical(manifest))
    return manifest, time.monotonic() - start


class Stream:
    def __init__(self, kind, seed, root=None, fixed=False):
        self.kind, self.seed, self.fixed = kind, seed, fixed
        self.batch = 2 if kind == 'lm' else 16
        self.permutations = {}
        self.cursor = 0
        if kind == 'lm':
            root = Path(root)
            self.manifest = json.loads((root / 'manifest.json').read_bytes())
            check = dict(self.manifest); claimed = check.pop('hash')
            if sha256(canonical(check)).hexdigest() != claimed: raise ValueError('dataset manifest hash mismatch')
            self.splits = {}
            for split in ('train', 'tune', 'monitor'):
                raw = (root / (split + '.bin')).read_bytes()
                if sha256(raw).hexdigest() != self.manifest['splits'][split]['sha256']: raise ValueError('dataset bytes mismatch')
                count = len(raw) // 129
                self.splits[split] = torch.from_numpy(np.frombuffer(raw[:count * 129], dtype=np.uint8).copy().reshape(count, 129))
            self.n = len(self.splits['train'])
        elif kind == 'residual':
            self.splits = {}
            for split, n, s in [('train', 4096, 10001), ('validation', 1024, 10002)]:
                x = torch.randn(n, 16, generator=torch.Generator().manual_seed(s))
                y = (x[:, 0] + .5 * x[:, 1] - .25 * x[:, 2] > 0).long()
                self.splits[split] = (x, y)
            self.n = 4096
            self.manifest = {'kind': 'seeded residual', 'train_seed': 10001, 'validation_seed': 10002, 'train': 4096, 'validation': 1024}
            self.manifest['hash'] = sha256(canonical(self.manifest)).hexdigest()
        else:
            raise ValueError('unknown data kind')

    def ids(self, step, worker):
        steps_per_epoch = self.n // (4 * self.batch)
        epoch, offset = divmod(0 if self.fixed else step, steps_per_epoch)
        if epoch not in self.permutations:
            raw = canonical(['data', self.seed, epoch])
            g = torch.Generator().manual_seed(int.from_bytes(sha256(raw).digest()[:8], 'big'))
            self.permutations[epoch] = torch.randperm(self.n, generator=g)
        return self.permutations[epoch][worker::4][offset * self.batch:(offset + 1) * self.batch]

    def next(self):
        batches = [self.batch_for(self.cursor, worker) for worker in range(4)]
        self.cursor += 1
        return batches

    def batch_for(self, step, worker):
        idx = self.ids(step, worker)
        if self.kind == 'lm':
            b = self.splits['train'][idx].long()
            return b[:, :128], b[:, 1:]
        x, y = self.splits['train']
        return x[idx], y[idx]

    def state(self):
        return {'kind': self.kind, 'seed': self.seed, 'fixed': self.fixed, 'cursor': self.cursor, 'dataset_hash': self.manifest['hash'], 'dropped_segments_per_epoch': self.n % (4 * self.batch)}

    def restore(self, state):
        expected = self.state()
        expected['cursor'] = state.get('cursor')
        if expected != state or type(state['cursor']) is not int or state['cursor'] < 0:
            raise ValueError('incompatible data state')
        self.cursor = state['cursor']

    def unique_segments(self, steps):
        return len({int(v) for s in range(steps) for i in range(4) for v in self.ids(s, i)})

    def evaluation_batches(self, split):
        if self.kind == 'lm':
            if split not in ('tune', 'monitor'): raise ValueError('Phase 4 never reads test metrics')
            data = self.splits[split][:1024]
            if len(data) != 1024: raise ValueError('evaluation prefix is too short')
            for b in data.split(16):
                b = b.long(); yield b[:, :128], b[:, 1:]
        else:
            if split == 'fixed':
                x, y = self.splits['train']
                for worker in range(4):
                    ids = self.ids(0, worker); yield x[ids], y[ids]
                return
            x, y = self.splits['validation']
            for start in range(0, len(y), 128): yield x[start:start+128], y[start:start+128]


def prepare_test(root, freeze_path):
    """Separate frozen test artifact; never changes the train/validation identity."""
    from .engine import provenance
    import pyarrow.parquet as pq
    freeze = json.loads(Path(freeze_path).read_text())
    if freeze['runtime_source'] != provenance(): raise ValueError('test requires exact frozen source/runtime')
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    path = root/'test.parquet'; url = BASE+'wikitext-2-raw-v1/test-00000-of-00001.parquet'
    if not path.exists():
        temporary = path.with_suffix('.partial')
        with urllib.request.urlopen(url, timeout=60) as response, temporary.open('wb') as out:
            while chunk := response.read(1024*1024): out.write(chunk)
        pq.read_metadata(temporary); temporary.replace(path)
    rows = pq.read_table(path, columns=['text'])['text'].to_pylist()
    raw = '\n'.join(rows).encode('utf-8')
    result = {'dataset': 'Salesforce/wikitext', 'revision': REVISION, 'url': url,
              'license': ['CC-BY-SA-3.0', 'GFDL'], 'attribution': 'WikiText authors and Wikipedia contributors',
              'parquet_sha256': sha256(path.read_bytes()).hexdigest(), 'rows': len(rows),
              'bytes': len(raw), 'sha256': sha256(raw).hexdigest(), 'segments': len(raw)//129,
              'discarded_bytes': len(raw)%129, 'target_count': len(raw)//129*128,
              'freeze_sha256': sha256(Path(freeze_path).read_bytes()).hexdigest()}
    manifest = root/'test_manifest.json'
    if manifest.exists() and json.loads(manifest.read_text()) != result: raise ValueError('test artifact changed')
    (root/'test.bin').write_bytes(raw); manifest.write_bytes(canonical(result))
    return result


def test_batches(root):
    root = Path(root); manifest = json.loads((root/'test_manifest.json').read_bytes())
    raw = (root/'test.bin').read_bytes()
    if manifest['revision'] != REVISION or manifest['sha256'] != sha256(raw).hexdigest(): raise ValueError('test bytes changed')
    count = len(raw)//129
    data = torch.from_numpy(np.frombuffer(raw[:count*129], dtype=np.uint8).copy().reshape(count, 129))
    for batch in data.split(16):
        batch = batch.long(); yield batch[:, :128], batch[:, 1:]

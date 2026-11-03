"""Canonical synthetic checkpoint bundles, not crash-safe distributed disk I/O."""
from array import array
from collections import Counter
import json
import math
import platform
import sys
import struct
from .manifest import Manifest, canonical, digest, source_hash
from .protocol import Harness, ProtocolError
from .wire import tensor_bytes, values

PERSISTENT = ('w', 'x', 'a', 'v', 'b')
CURSORS = ('step', 'data_cursor', 'rng_cursor', 'scheduler_position', 'round')


def runtime():
    return {'implementation': sys.implementation.name, 'python': platform.python_version()}


def worker_state(worker):
    return dict({key: getattr(worker, key) for key in CURSORS},
                buffers={key: {name: tensor_bytes(v).hex() for name, v in getattr(worker, key).items()}
                         for key in PERSISTENT})


def validate_boundary(h):
    h.require(h.phase == 'RELEASED', 'checkpoint requires complete release')
    h.require(h.release_record == {'round': h.round, 'workers': [0, 1, 2, 3],
                                  'candidates': h._agreed(False)}, 'invalid release record')
    for i, w in h.workers.items():
        owned = {t.name: t.size for t in h.manifest.owned(i)}
        h.require(not w.installed and not w.d and not w.next_b, 'partial worker state')
        for key in PERSISTENT:
            buffers = getattr(w, key)
            h.require(set(buffers) == set(owned), 'state ownership mismatch')
            for name, data in buffers.items():
                h.require(len(data) == owned[name] and all(math.isfinite(v) for v in data), 'invalid state tensor')
        h.require(all(tensor_bytes(w.w[name]) == tensor_bytes(w.x[name]) for name in owned), 'uncommitted local endpoint')
        h.require(w.round == h.round and w.step == h.round * h.manifest.H and
                  w.data_cursor == w.rng_cursor == w.scheduler_position == w.step, 'invalid synthetic cursor')


def checkpoint(h):
    validate_boundary(h)
    files = {f'worker-{i}.json': worker_state(w) for i, w in h.workers.items()}
    return canonical({'format': 1, 'runtime': runtime(), 'manifest': h.manifest.to_dict(),
                      'manifest_hash': h.manifest.hash, 'round': h.round,
                      'release_record': h.release_record, 'files': files,
                      'file_hashes': {name: digest(data) for name, data in files.items()},
                      'accounting': {'sent': dict(h.sent), 'payloads': dict(h.payloads),
                                     'messages': dict(h.messages), 'events': h.events,
                                     'queue_peak_bytes': h.queue_peak_bytes}})


def restore(raw):
    try:
        data = json.loads(raw)
        if set(data) != {'format', 'runtime', 'manifest', 'manifest_hash', 'round', 'release_record',
                         'files', 'file_hashes', 'accounting'} or data['format'] != 1 or data['runtime'] != runtime():
            raise ValueError('incompatible checkpoint format/runtime')
        manifest = Manifest.from_dict(data['manifest'])
        if type(data['round']) is not int or data['round'] < 0:
            raise ValueError('invalid checkpoint round')
        if manifest.hash != data['manifest_hash'] or manifest.code_hash != source_hash():
            raise ValueError('manifest/source hash mismatch')
        expected = {f'worker-{i}.json' for i in range(4)}
        if set(data['files']) != expected or set(data['file_hashes']) != expected:
            raise ValueError('incomplete worker file manifest')
        h = Harness(manifest)
        for i, w in h.workers.items():
            name = f'worker-{i}.json'
            state = data['files'][name]
            if digest(state) != data['file_hashes'][name] or set(state) != set(CURSORS) | {'buffers'} or set(state['buffers']) != set(PERSISTENT):
                raise ValueError('corrupt or incomplete worker file')
            for key in CURSORS:
                if type(state[key]) is not int or state[key] < 0:
                    raise ValueError('invalid state cursor')
                setattr(w, key, state[key])
            for key in PERSISTENT:
                setattr(w, key, {name: array('f', values(bytes.fromhex(value)))
                                for name, value in state['buffers'][key].items()})
        h.round, h.release_record = data['round'], data['release_record']
        validate_boundary(h)
        accounting = data['accounting']
        if set(accounting) != {'sent', 'payloads', 'messages', 'events', 'queue_peak_bytes'}:
            raise ValueError('incomplete accounting')
        for key in ('sent', 'payloads', 'messages'):
            if any(type(value) is not int or value < 0 for value in accounting[key].values()):
                raise ValueError('invalid byte/message counter')
            setattr(h, key, Counter(accounting[key]))
        h.events, h.queue_peak_bytes = accounting['events'], accounting['queue_peak_bytes']
        if type(h.queue_peak_bytes) is not int or h.queue_peak_bytes < 0:
            raise ValueError('invalid transport storage counter')
        if checkpoint(h) != canonical(data):
            raise ValueError('noncanonical or inconsistent boundary state')
        return h
    except (ValueError, TypeError, KeyError, OverflowError, AttributeError, struct.error) as exc:
        raise ProtocolError('invalid checkpoint: ' + str(exc)) from exc

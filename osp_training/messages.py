"""Bounded canonical application frames over direct AF_UNIX socketpairs.

Counters measure successful sender writes across processes. They are not IP/WAN
wire counters. The Phase 3 fixture/schema stays unchanged; this is schema 2.
"""
from collections import Counter
from hashlib import sha256
import json
import socket
import struct
import time
import torch
from .engine import canonical

CHUNK = 1024 * 1024
HEADER_LIMIT = 256 * 1024
TENSORS = ('DELTA', 'GRAD', 'MEAN', 'SNAPSHOT')
CONTROLS = {
    'INIT': {'hashes', 'shapes', 'pid'}, 'LOCAL': {'count'},
    'LOCAL_DONE': {'losses', 'norms', 'seconds', 'step'}, 'REDUCE': set(),
    'NORM': {'squares'}, 'FACTOR': {'norm', 'factor'},
    'PREPARED': {'hashes'}, 'COMMIT': {'hashes'}, 'INSTALLED': {'hashes'},
    'RELEASE': {'hashes', 'workers'}, 'RELEASED': {'step'},
    'EVALUATE': {'split', 'hashes'}, 'SNAPSHOT_REQUEST': {'component', 'hash'},
    'EVALUATION_DONE': set(), 'EVAL_RESULT': {'metrics'},
    'SAVE': {'path'}, 'SAVED': {'file', 'hash', 'bytes', 'state_hash'},
    'INSPECT': set(), 'INSPECTED': {'state_hash', 'inventory', 'clipped', 'rss', 'stats', 'profile'},
    'STOP': set(), 'ACK': {'message_hash'},
}
SCHEMA = {'version': 2, 'chunk_bytes': CHUNK, 'header_limit': HEADER_LIMIT,
          'header': ['run_id', 'manifest_hash', 'round', 'phase', 'component_id', 'chunk_id',
                     'sender_id', 'recipient_id', 'holder_count', 'shape', 'dtype',
                     'payload_length', 'payload_hash', 'metadata'],
          'controls': {k: sorted(v) for k, v in CONTROLS.items()}}


def category(phase):
    if phase == 'INIT': return 'initialization'
    if phase in ('EVALUATE', 'SNAPSHOT_REQUEST', 'SNAPSHOT', 'EVALUATION_DONE', 'EVAL_RESULT'): return 'snapshot_evaluation'
    if phase in ('SAVE', 'SAVED'): return 'checkpoint'
    if phase in ('NORM', 'FACTOR'): return 'scalar_norm'
    if phase in TENSORS: return 'training_tensor'
    return 'training_control'


class Endpoint:
    def __init__(self, name, peers, run_id, manifest_hash, timeout=120):
        self.name, self.peers, self.run_id, self.manifest_hash = name, peers, run_id, manifest_hash
        self.round = 0
        self.sent = Counter(); self.payload = Counter(); self.frames = Counter(); self.by_peer = Counter()
        self.wait_seconds = 0.; self.max_frame = 0; self.accepted = {}
        self.max_python_buffers = 0
        for peer in peers.values(): peer.settimeout(timeout)

    def send(self, peer, phase, metadata=None, *, component='', chunk=-1, holders=0, shape=None, payload=b'', charge=None):
        header = dict(run_id=self.run_id, manifest_hash=self.manifest_hash, round=self.round,
                      phase=phase, component_id=component, chunk_id=chunk, sender_id=self.name,
                      recipient_id=peer, holder_count=holders, shape=[] if shape is None else shape,
                      dtype='float32' if payload else 'none', payload_length=len(payload),
                      payload_hash=sha256(payload).hexdigest(), metadata=metadata or {})
        encoded = canonical(header)
        if len(encoded) > HEADER_LIMIT or len(payload) > CHUNK: raise ValueError('frame exceeds frozen limit')
        raw = struct.pack('>Q', len(encoded)) + encoded + payload
        cat = charge or category(phase)
        self.frames[cat] += 1
        self.max_frame = max(self.max_frame, len(raw))
        self.max_python_buffers = max(self.max_python_buffers, len(raw)+len(encoded)+len(payload))
        before = time.monotonic(); offset = 0
        while offset < len(raw):
            size = self.peers[peer].send(memoryview(raw)[offset:])
            if not size: raise EOFError('peer closed during send')
            self.sent[cat] += size; self.by_peer[peer] += size
            self.payload[cat] += max(0, offset+size-max(offset, 8+len(encoded)))
            offset += size
        self.wait_seconds += time.monotonic() - before
        return sha256(raw).hexdigest()

    def _read(self, peer, count):
        data = bytearray(count); view = memoryview(data); offset = 0
        while offset < count:
            size = self.peers[peer].recv_into(view[offset:])
            if size == 0: raise EOFError('peer closed before complete frame')
            offset += size
        return data

    def receive(self, peer, phase, *, component='', chunk=-1, holders=0, shape=None, payload_size=None):
        while True:
            before = time.monotonic()
            prefix = self._read(peer, 8)
            length, = struct.unpack('>Q', prefix)
            if not 0 < length <= HEADER_LIMIT: raise ValueError('invalid header length')
            encoded = self._read(peer, length)
            header = json.loads(encoded)
            if (not isinstance(header, dict) or set(header) != set(SCHEMA['header'])
                    or canonical(header) != encoded): raise ValueError('invalid canonical header')
            size = header['payload_length']
            if type(size) is not int or not 0 <= size <= CHUNK: raise ValueError('invalid payload size')
            payload = self._read(peer, size)
            self.wait_seconds += time.monotonic() - before
            self.max_frame = max(self.max_frame, 8 + length + size)
            self.max_python_buffers = max(self.max_python_buffers, 2*(8+length+size))
            if sha256(payload).hexdigest() != header['payload_hash']: raise ValueError('payload corruption')
            if (header['run_id'] != self.run_id or header['manifest_hash'] != self.manifest_hash
                    or type(header['round']) is not int or header['round'] != self.round
                    or header['sender_id'] != peer or header['recipient_id'] != self.name):
                raise ValueError('wrong run, version, round, or sender')
            actual = header['phase']
            if (type(header['chunk_id']) is not int or type(header['holder_count']) is not int
                    or not isinstance(header['shape'], list)
                    or any(type(d) is not int or d <= 0 for d in header['shape'])):
                raise ValueError('invalid chunk/holder/shape types')
            if actual in TENSORS:
                if header['metadata'] or header['dtype'] != 'float32' or not size or size % 4:
                    raise ValueError('invalid tensor body')
                if not torch.isfinite(torch.frombuffer(payload, dtype=torch.float32)).all(): raise ValueError('nonfinite payload')
            elif actual in CONTROLS:
                if (size or header['dtype'] != 'none' or header['shape'] != [] or header['component_id'] != ''
                        or header['chunk_id'] != -1 or header['holder_count'] != 0
                        or not isinstance(header['metadata'], dict) or set(header['metadata']) != CONTROLS[actual]):
                    raise ValueError('invalid control fields')
            else: raise ValueError('unknown phase')
            digest = sha256(prefix + encoded + payload).hexdigest()
            key = (peer, actual, header['component_id'], header['chunk_id'])
            if actual in TENSORS and key in self.accepted:
                if self.accepted[key] != digest: raise ValueError('conflicting duplicate')
                self.send(peer, 'ACK', {'message_hash': digest}, charge='retries')
                continue
            expected = dict(component_id=component, chunk_id=chunk,
                            holder_count=holders, shape=[] if shape is None else shape)
            if phase is not None: expected['phase'] = phase
            if any(header[k] != v for k, v in expected.items()): raise ValueError('unexpected phase/component/chunk/shape')
            if payload_size is not None and size != payload_size: raise ValueError('unexpected tensor chunk length')
            if actual in TENSORS:
                self.accepted[key] = digest
                self.send(peer, 'ACK', {'message_hash': digest}, charge=category(actual))
            self.last_phase = actual
            self.last_received_size = 8 + length + size
            return header['metadata'], payload

    def tensor_send(self, peer, phase, tensor, name, chunk, holders, shape):
        payload = tensor.detach().contiguous().numpy().tobytes()
        digest = self.send(peer, phase, component=name, chunk=chunk, holders=holders, shape=shape, payload=payload)
        metadata, _ = self.receive(peer, 'ACK')
        if metadata['message_hash'] != digest: raise ValueError('wrong acknowledgement')

    def tensor_receive(self, peer, phase, name, chunk, holders, shape, count):
        _, payload = self.receive(peer, phase, component=name, chunk=chunk, holders=holders, shape=shape, payload_size=count*4)
        return torch.frombuffer(payload, dtype=torch.float32)

    def stats(self):
        return {'application_bytes': sum(self.sent.values()), 'by_category': dict(self.sent),
                'payload_by_category': dict(self.payload), 'messages_by_category': dict(self.frames),
                'by_recipient': dict(self.by_peer), 'socket_wait_seconds': self.wait_seconds,
                'max_single_frame_bytes': self.max_frame,
                'max_explicit_frame_buffer_bytes': self.max_python_buffers}

    def close(self):
        for sock in self.peers.values(): sock.close()

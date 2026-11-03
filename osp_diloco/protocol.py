"""Small, synchronous event simulator for synthetic local endpoints.

Workers hold only their manifest tensors. The harness drives in-memory messages;
its transport inbox and test inputs are not worker tensors or a network service.
"""
from array import array
from collections import Counter
from hashlib import sha256
import math
from .manifest import initialize, digest
from .wire import encode, decode, f32, tensor_bytes, tensor_hash, values


class ProtocolError(RuntimeError):
    pass


class Snapshot:
    def __init__(self, round_id, tensors, aliases):
        self.round, self.tensors, self.aliases = round_id, tensors, dict(aliases)

    def __getitem__(self, name):
        return self.tensors[self.aliases.get(name, name)]


class Worker:
    def __init__(self, manifest, worker_id):
        self.id = worker_id
        self.w = {t.name: initialize(manifest.seed, t) for t in manifest.owned(worker_id)}
        self.x = {k: array('f', v) for k, v in self.w.items()}
        self.a = {k: array('f', [0]) * len(v) for k, v in self.w.items()}
        self.v = {k: array('f', v) for k, v in self.a.items()}
        self.b = {k: array('f', v) for k, v in self.a.items()}
        self.d, self.next_b = {}, {}
        self.step = self.data_cursor = self.rng_cursor = self.scheduler_position = 0
        self.round = 0
        self.installed = False

    def hashes(self, candidate=False):
        weights, momentum = (self.w, self.next_b) if candidate else (self.x, self.b)
        return {name: {'x': tensor_hash(weights[name]), 'b': tensor_hash(momentum[name])} for name in weights}


class Harness:
    DEADLINE = 10

    def __init__(self, manifest):
        self.manifest = manifest
        self.workers = {i: Worker(manifest, i) for i in range(4)}
        self.round, self.phase, self.clock = 0, 'RELEASED', 0
        self.sent, self.payloads, self.messages = Counter(), Counter(), Counter()
        self.events = []  # Metadata only; never archive sent tensor frames.
        self.queue_peak_bytes = 0
        self.route = None  # Test fault injector: raw frame -> iterable of delivered bytes.
        self.candidates = {}
        self.release_record = {'round': 0, 'workers': [0, 1, 2, 3], 'candidates': self._agreed(False)}
        for i, w in self.workers.items():
            self._control('INIT', i, 'coordinator', {'hashes': w.hashes()})

    def abort(self, reason):
        self.phase = 'ABORTED'
        self.events.append({'event': 'abort', 'round': self.round, 'reason': reason})
        raise ProtocolError(reason)

    def require(self, condition, reason):
        if not condition:
            self.abort(reason)

    def _agreed(self, candidate):
        hashes = {}
        for t in self.manifest.tensors:
            owner_hashes = [self.workers[i].hashes(candidate)[t.name] for i in t.holders]
            self.require(len({digest(h) for h in owner_hashes}) == 1, 'holder hash disagreement')
            hashes[t.name] = owner_hashes[0]
        return hashes

    def _frame(self, phase, sender, recipient, tensor=None, chunk=-1, payload=b'', metadata=None):
        return encode({'run_id': self.manifest.run_id, 'manifest_hash': self.manifest.hash,
                       'round': self.round, 'phase': phase, 'component_id': tensor.name if tensor else '',
                       'chunk_id': chunk, 'sender_id': sender, 'recipient_id': recipient,
                       'holder_count': len(tensor.holders) if tensor else 0,
                       'shape': list(tensor.shape) if tensor else [], 'dtype': 'float32' if tensor else 'none',
                       'metadata': metadata or {}}, payload)

    def _send(self, raw):
        original, _ = decode(raw)
        delivered = list(self.route(raw)) if self.route else [raw]
        self.queue_peak_bytes = max(self.queue_peak_bytes, sum(len(p) for p in delivered))
        # A lost transmission is still sent. Injected duplicates are additional sends.
        for packet in delivered or [raw]:
            try:
                header, payload = decode(packet)
                payload_len = len(payload)
            except (ValueError, TypeError, OverflowError):
                payload_len = 0
            sender, phase = str(original['sender_id']), original['phase']
            self.sent[sender] += len(packet)
            self.payloads[phase] += payload_len
            self.messages[phase] += 1
            self.events.append({'event': 'send', 'sender': sender, 'phase': phase,
                                'bytes': len(packet), 'payload_bytes': payload_len})
        return delivered

    def _receive(self, raw, expected):
        try:
            header, payload = decode(raw)
        except (ValueError, TypeError, OverflowError, KeyError) as exc:
            self.events.append({'event': 'reject', 'reason': 'malformed message: ' + str(exc)})
            return None
        wanted, _ = decode(expected)
        for key in wanted:
            if key not in ('payload_length', 'payload_hash', 'metadata'):
                if type(header[key]) is not type(wanted[key]) or header[key] != wanted[key]:
                    self.events.append({'event': 'reject', 'reason': 'wrong envelope ' + key})
                    return None
        if header['payload_length'] != wanted['payload_length']:
            self.events.append({'event': 'reject', 'reason': 'wrong payload length'})
            return None
        return header, payload

    def _arrived(self, condition, reason):
        if not condition:
            self.clock = self.DEADLINE
            self.abort(reason + ' at fixed simulated deadline')

    def _ack(self, raw):
        h, _ = decode(raw)
        ack = self._frame('ACK', h['recipient_id'], h['sender_id'], metadata={'message_hash': sha256(raw).hexdigest()})
        responses = self._send(ack)
        valid = False
        for response in responses:
            decoded = self._receive(response, ack)
            if decoded:
                metadata = decoded[0]['metadata']
                self.require(not valid or metadata == decode(ack)[0]['metadata'], 'conflicting acknowledgement duplicate')
                if metadata == decode(ack)[0]['metadata']:
                    valid = True
                else:
                    self.events.append({'event': 'reject', 'reason': 'wrong acknowledgement metadata'})
        self._arrived(valid, 'missing acknowledgement')

    def _control(self, phase, sender, recipient, metadata):
        raw = self._frame(phase, sender, recipient, metadata=metadata)
        delivered = self._send(raw)
        valid = None
        for packet in delivered:
            decoded = self._receive(packet, raw)
            if decoded:
                self.require(valid is None or decoded[0]['metadata'] == valid, 'conflicting control duplicate ' + phase)
                if decoded[0]['metadata'] == metadata:
                    valid = decoded[0]['metadata']
                else:
                    self.events.append({'event': 'reject', 'reason': 'wrong control metadata ' + phase})
        self._arrived(valid is not None, 'missing control ' + phase)
        return valid

    def begin(self, endpoints):
        self.require(self.phase == 'RELEASED', 'local work requires a released boundary')
        for i, w in self.workers.items():
            owned = {t.name: t.size for t in self.manifest.owned(i)}
            for buffer in (w.w, w.x, w.a, w.v, w.b):
                self.require(set(buffer) == set(owned), 'local state ownership mismatch')
                self.require(all(len(data) == owned[name] and all(math.isfinite(v) for v in data)
                                 for name, data in buffer.items()), 'invalid local state')
        self.require(self._agreed(False) == self.release_record['candidates'], 'committed state changed')
        self.phase, self.clock = 'LOCAL', 0
        self.require(set(endpoints) == set(self.workers), 'missing worker')
        for i, w in self.workers.items():
            self.require(set(endpoints[i]) == set(w.w), 'endpoint ownership mismatch')
            for name, x in w.x.items():
                supplied = endpoints[i][name]
                self.require(len(supplied) == len(x) and all(math.isfinite(v) for v in supplied), 'invalid endpoint')
                try:
                    w.w[name][:] = array('f', supplied)
                    self.require(all(math.isfinite(v) for v in w.w[name]), 'nonfinite FP32 endpoint')
                    w.d[name] = array('f', (f32(a - b) for a, b in zip(x, w.w[name])))
                except (OverflowError, ValueError):
                    self.abort('unrepresentable endpoint/delta')
                w.next_b[name] = array('f', [0]) * len(x)
            w.step += self.manifest.H
            w.data_cursor += self.manifest.H
            w.rng_cursor += self.manifest.H
            w.scheduler_position = w.step
        self.phase = 'REDUCE'

    def reduce(self, order=None):
        self.require(self.phase == 'REDUCE', 'reduce in wrong phase')
        width = self.manifest.chunk_bytes // 4
        for t in self.manifest.tensors:
            reducer = t.holders[0]
            for chunk, start in enumerate(range(0, t.size, width)):
                end = min(t.size, start + width)
                inbox, seen = {}, {}
                senders = list(t.holders[1:])
                schedule = order(senders) if order else senders
                for sender in schedule:
                    self.require(sender in senders, 'unknown sender')
                    raw = self._frame('DELTA', sender, reducer, t, chunk,
                                      tensor_bytes(self.workers[sender].d[t.name][start:end]))
                    for packet in self._send(raw):
                        if self._receive(packet, raw) is None:
                            continue
                        packet_hash = sha256(packet).hexdigest()
                        if sender in seen:
                            self.require(packet_hash == seen[sender], 'conflicting duplicate')
                        else:
                            seen[sender] = packet_hash
                            inbox[sender] = packet
                        self._ack(packet)
                self.queue_peak_bytes = max(self.queue_peak_bytes, sum(len(p) for p in inbox.values()))
                self._arrived(set(inbox) == set(senders), 'missing delta')
                mean = array('f', self.workers[reducer].d[t.name][start:end])
                for sender in senders:  # Stable worker-ID order, independent of arrival.
                    _, payload = decode(inbox.pop(sender))
                    for k, v in enumerate(values(payload)):
                        try:
                            mean[k] = f32(mean[k] + v)
                        except OverflowError:
                            self.abort('FP32 reduction overflow')
                for k in range(len(mean)):
                    mean[k] = f32(mean[k] / len(t.holders))
                for holder in t.holders:
                    own_mean = mean
                    if holder != reducer:
                        raw = self._frame('MEAN', reducer, holder, t, chunk, tensor_bytes(mean))
                        packets = self._send(raw)
                        first = None
                        for packet in packets:
                            decoded = self._receive(packet, raw)
                            if decoded is None:
                                continue
                            self.require(first is None or packet == first, 'conflicting mean duplicate')
                            first = packet
                            self._ack(packet)
                        self._arrived(first is not None, 'missing mean')
                        own_mean = values(decode(first)[1])
                    w = self.workers[holder]
                    for k, d in enumerate(own_mean, start):
                        try:
                            b = f32(f32(f32(self.manifest.mu) * w.b[t.name][k]) + d)
                            x = f32(w.x[t.name][k] - f32(f32(self.manifest.eta) * f32(d + f32(f32(self.manifest.mu) * b))))
                        except OverflowError:
                            self.abort('FP32 outer overflow')
                        self.require(math.isfinite(b) and math.isfinite(x), 'nonfinite candidate')
                        w.next_b[t.name][k], w.w[t.name][k] = b, x
        self.phase = 'PREPARED'

    def prepare(self):
        self.require(self.phase == 'PREPARED', 'prepare in wrong phase')
        received = {i: self._control('PREPARED', i, 'coordinator', {'hashes': w.hashes(True)})['hashes']
                    for i, w in self.workers.items()}
        self.candidates = {}
        for t in self.manifest.tensors:
            hashes = [received[i][t.name] for i in t.holders]
            self.require(len({digest(h) for h in hashes}) == 1, 'candidate hash disagreement')
            self.candidates[t.name] = hashes[0]
        self.phase = 'COMMIT'

    def install(self, workers=(0, 1, 2, 3)):
        self.require(self.phase == 'COMMIT', 'install in wrong phase')
        for i in workers:
            self.require(i in self.workers and not self.workers[i].installed, 'invalid installation')
            self._control('COMMIT', 'coordinator', i, {'candidates': self.candidates})
            w = self.workers[i]
            self.require(all(w.hashes(True)[name] == self.candidates[name] for name in w.w), 'candidate changed before install')
            w.installed = True
            self._control('INSTALLED', i, 'coordinator', {'hashes': w.hashes(True)})

    def release(self):
        self.require(self.phase == 'COMMIT' and all(w.installed for w in self.workers.values()), 'partial install cannot release')
        self.require(self._agreed(True) == self.candidates, 'candidate changed before release')
        record = {'candidates': self.candidates, 'workers': [0, 1, 2, 3]}
        # Validate all deliveries before exposing the simulator's complete record.
        for i in self.workers:
            self._control('RELEASE', 'coordinator', i, record)
        for w in self.workers.values():
            for name in w.w:
                w.x[name][:], w.b[name][:] = w.w[name], w.next_b[name]
            w.d.clear()
            w.next_b.clear()
            w.round += 1
            w.installed = False
        self.round += 1
        self.release_record = dict(record, round=self.round)
        self.phase = 'RELEASED'

    def run_round(self, endpoints, order=None):
        self.begin(endpoints)
        self.reduce(order)
        self.prepare()
        self.install()
        self.release()

    def snapshot(self):
        self.require(self.phase == 'RELEASED', 'snapshot requires complete release')
        self.phase = 'EVALUATING'
        release_hash = digest(self.release_record)
        assembled = {}
        width = self.manifest.chunk_bytes // 4
        for t in self.manifest.tensors:
            holder = t.holders[0]
            self._control('SNAPSHOT_REQUEST', 'evaluator', holder,
                          {'release_hash': release_hash, 'component': t.name})
            assembled[t.name] = array('f')
            for chunk, start in enumerate(range(0, t.size, width)):
                raw = self._frame('SNAPSHOT', holder, 'evaluator', t, chunk,
                                  tensor_bytes(self.workers[holder].x[t.name][start:start + width]))
                first = None
                for packet in self._send(raw):
                    decoded = self._receive(packet, raw)
                    if decoded is None:
                        continue
                    self.require(first is None or packet == first, 'conflicting snapshot duplicate')
                    first = packet
                    self._ack(packet)
                self._arrived(first is not None, 'missing snapshot chunk')
                assembled[t.name].extend(values(decode(first)[1]))
            self.require(tensor_hash(assembled[t.name]) == self.release_record['candidates'][t.name]['x'],
                         'snapshot hash differs from release')
        self._control('EVALUATION_DONE', 'evaluator', 'coordinator', {'release_hash': release_hash})
        for i in self.workers:
            self._control('EVALUATION_DONE', 'coordinator', i, {'release_hash': release_hash})
        self.phase = 'RELEASED'
        return Snapshot(self.round, assembled, self.manifest.aliases)

    def advance(self, ticks):
        self.require(type(ticks) is int and ticks >= 0, 'invalid clock')
        self.clock += ticks
        if self.phase != 'RELEASED' and self.clock >= self.DEADLINE:
            self.abort('fixed simulated deadline reached')

    def fail(self, reason='coordinator failure'):
        self.abort(reason)

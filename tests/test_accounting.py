from array import array
import json
import struct
import unittest
from osp_diloco.accounting import inventory
from osp_diloco.manifest import Manifest, Tensor
from osp_diloco.protocol import Harness, ProtocolError
from osp_diloco.wire import decode, encode
from test_messages import changed
from test_round import tiny, endpoints


class AccountingTests(unittest.TestCase):
    def test_exact_sender_frames_tensor_formula_and_snapshot_unique_alias(self):
        base = tiny()
        m = Manifest(base.tensors, (('tied', 'shared'),), chunk_bytes=8)
        h = Harness(m)
        initial = sum(h.sent.values())
        frames = []
        def record(raw):
            frames.append(raw)  # Test-only byte oracle, not production history.
            return [raw]
        h.route = record
        h.run_round(endpoints(h))
        # pair: 3 coordinates * (2-1), shared: 2 * (4-1), singleton: zero.
        self.assertEqual(h.payloads['DELTA'] + h.payloads['MEAN'], 2 * 4 * (3 + 6))
        snapshot = h.snapshot()
        self.assertEqual(set(snapshot.tensors), {'pair', 'shared', 'single'})
        self.assertIs(snapshot['shared'], snapshot['tied'])
        self.assertEqual(h.payloads['SNAPSHOT'], 4 * 6)
        self.assertEqual(sum(h.sent.values()) - initial, sum(len(raw) for raw in frames))
        independent = {}
        for raw in frames:
            length, = struct.unpack('>Q', raw[:8])
            header = json.loads(raw[8:8 + length])
            self.assertEqual(len(raw), 8 + length + header['payload_length'])
            sender = str(header['sender_id'])
            independent[sender] = independent.get(sender, 0) + len(raw)
        for sender, count in independent.items():
            startup = sum(e['bytes'] for e in h.events if e.get('phase') == 'INIT' and e.get('sender') == sender)
            self.assertEqual(h.sent[sender], count + startup)
        self.assertEqual(h.phase, 'RELEASED')

    def test_snapshot_reads_reference_and_rejects_unreleased_mixed_corrupt_snapshot(self):
        h = Harness(tiny())
        h.workers[0].w['pair'][0] = 99
        self.assertEqual(h.snapshot()['pair'][0], 1)
        h.begin(endpoints(h))
        with self.assertRaises(ProtocolError): h.snapshot()
        for mutation in ('round', 'values', 'holder', 'missing'):
            h = Harness(tiny())
            h.run_round(endpoints(h))
            def route(raw):
                header, payload = decode(raw)
                if header['phase'] != 'SNAPSHOT': return [raw]
                if mutation == 'round': return [changed(raw, round=0)]
                if mutation == 'holder': return [changed(raw, sender_id=99)]
                if mutation == 'missing': return []
                return [encode(header, bytes(len(payload)))]
            h.route = route
            with self.subTest(mutation=mutation), self.assertRaises(ProtocolError): h.snapshot()
            self.assertEqual(h.phase, 'ABORTED')

    def test_actual_named_array_storage_and_buffer_identity(self):
        h = Harness(tiny())
        identities = {i: {name: id(v) for name, v in w.w.items()} for i, w in h.workers.items()}
        for i, report in inventory(h).items():
            p = sum(t.size for t in h.manifest.owned(i))
            self.assertEqual(report['numeric_bytes'], 20 * p)
            self.assertEqual(report['nonowned_names'], [])
            self.assertTrue(report['all_buffers_distinct'])
        h.begin(endpoints(h))
        for i, report in inventory(h).items():
            p = sum(t.size for t in h.manifest.owned(i))
            self.assertEqual(report['numeric_bytes'], 28 * p)
            self.assertEqual(report['by_buffer']['d'], 4 * p)
            self.assertEqual(report['by_buffer']['next_b'], 4 * p)
        h.reduce(); h.prepare(); h.install(); h.release()
        for i, w in h.workers.items():
            self.assertEqual(identities[i], {name: id(v) for name, v in w.w.items()})
            self.assertFalse(w.d or w.next_b)
            self.assertTrue(all(isinstance(v, array) and v.itemsize == 4 for v in w.w.values()))
        self.assertGreater(h.queue_peak_bytes, 0)

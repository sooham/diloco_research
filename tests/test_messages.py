import unittest
from osp_diloco.protocol import Harness, ProtocolError
from osp_diloco.wire import decode, encode, tensor_bytes
from test_round import tiny, endpoints


def changed(raw, **changes):
    header, payload = decode(raw)
    header.update(changes)
    return encode(header, payload)


class MessageTests(unittest.TestCase):
    def test_reordered_delayed_and_duplicate_messages_keep_exact_state(self):
        a, b = Harness(tiny()), Harness(tiny())
        for _ in range(2):
            a.run_round(endpoints(a))
            b.begin(endpoints(b))
            b.advance(9)
            b.reduce(lambda senders: list(reversed(senders)) + senders)
            b.prepare(); b.install(); b.release()
            self.assertEqual(a.release_record, b.release_record)
            for i in a.workers:
                self.assertEqual(a.workers[i].x, b.workers[i].x)
        self.assertGreater(sum(b.sent.values()), sum(a.sent.values()))
        self.assertEqual(b.messages['ACK'], 2 * b.messages['MEAN'] + b.messages['MEAN'])

    def test_invalid_updates_rejected_then_valid_update_can_complete(self):
        mutations = [lambda raw: raw[:-1], lambda raw: changed(raw, run_id='wrong'),
                     lambda raw: changed(raw, manifest_hash='0' * 64),
                     lambda raw: changed(raw, sender_id=99), lambda raw: changed(raw, recipient_id=99),
                     lambda raw: changed(raw, component_id='absent'), lambda raw: changed(raw, chunk_id=50),
                     lambda raw: changed(raw, round=-1), lambda raw: changed(raw, round=1),
                     lambda raw: changed(raw, shape=[999]), lambda raw: changed(raw, dtype='float64'),
                     lambda raw: changed(raw, holder_count=99)]
        for mutate in mutations:
            with self.subTest(mutate=mutate):
                h = Harness(tiny())
                h.route = lambda raw: [mutate(raw), raw] if decode(raw)[0]['phase'] == 'DELTA' else [raw]
                h.run_round(endpoints(h))
                self.assertEqual(h.round, 1)
                self.assertTrue(any(e['event'] == 'reject' for e in h.events))

    def test_conflicting_duplicate_aborts_and_never_releases(self):
        h = Harness(tiny())
        def route(raw):
            header, payload = decode(raw)
            if header['phase'] == 'DELTA':
                return [raw, encode(header, tensor_bytes([0] * (len(payload) // 4)))]
            return [raw]
        h.route = route
        with self.assertRaisesRegex(ProtocolError, 'conflicting duplicate'):
            h.run_round(endpoints(h))
        self.assertEqual(h.round, 0)
        self.assertEqual(h.phase, 'ABORTED')

    def test_missing_or_corrupt_data_and_control_stops(self):
        for phase in ('DELTA', 'MEAN', 'ACK', 'PREPARED', 'COMMIT', 'INSTALLED', 'RELEASE'):
            for corruption in (False, True):
                with self.subTest(phase=phase, corruption=corruption):
                    h = Harness(tiny())
                    old_release = h.release_record.copy()
                    def route(raw):
                        header, payload = decode(raw)
                        if header['phase'] != phase: return [raw]
                        if not corruption: return []
                        if phase in ('DELTA', 'MEAN'):
                            return [encode(header, tensor_bytes([float('nan')] * (len(payload) // 4)))]
                        metadata = dict(header['metadata'])
                        metadata[next(iter(metadata))] = 'corrupt'
                        return [changed(raw, metadata=metadata)]
                    h.route = route
                    with self.assertRaises(ProtocolError): h.run_round(endpoints(h))
                    self.assertEqual(h.phase, 'ABORTED')
                    self.assertEqual(h.release_record, old_release)
                    self.assertEqual(h.clock, h.DEADLINE)

    def test_finite_corrupt_mean_is_caught_by_holder_hashes(self):
        h = Harness(tiny())
        def route(raw):
            header, payload = decode(raw)
            if header['phase'] == 'MEAN': return [encode(header, tensor_bytes([1] * (len(payload) // 4)))]
            return [raw]
        h.route = route
        with self.assertRaisesRegex(ProtocolError, 'candidate hash disagreement'):
            h.run_round(endpoints(h))
        self.assertEqual(h.round, 0)

    def test_conflicting_control_and_ack_duplicates_abort(self):
        for phase in ('PREPARED', 'COMMIT', 'RELEASE', 'ACK'):
            h = Harness(tiny())
            def route(raw):
                header, _ = decode(raw)
                if header['phase'] != phase: return [raw]
                metadata = dict(header['metadata'])
                metadata[next(iter(metadata))] = 'conflict'
                return [raw, changed(raw, metadata=metadata)]
            h.route = route
            with self.subTest(phase=phase), self.assertRaisesRegex(ProtocolError, 'conflicting'):
                h.run_round(endpoints(h))
            self.assertEqual(h.phase, 'ABORTED')
            self.assertEqual(h.round, 0)

    def test_partial_commit_timeout_coordinator_and_worker_failure(self):
        for failure in ('partial', 'timeout', 'coordinator', 'worker'):
            h = Harness(tiny())
            h.begin(endpoints(h)); h.reduce(); h.prepare(); h.install((0,))
            with self.subTest(failure=failure), self.assertRaises(ProtocolError):
                if failure == 'partial': h.release()
                elif failure == 'timeout': h.advance(10)
                else: h.fail(failure + ' failure')
            self.assertEqual(h.round, 0)
            self.assertEqual(h.workers[0].x['pair'][0], 1)
            with self.assertRaises(ProtocolError): h.begin(endpoints(h))

    def test_finite_inputs_overflow_safely(self):
        h = Harness(tiny())
        supplied = {i: {name: [-3e38] * len(x) for name, x in w.x.items()} for i, w in h.workers.items()}
        with self.assertRaises(ProtocolError): h.run_round(supplied)
        self.assertEqual(h.phase, 'ABORTED')
        self.assertEqual(h.round, 0)

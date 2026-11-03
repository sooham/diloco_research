from hashlib import sha256
import json
from pathlib import Path
import struct
import unittest
from osp_diloco.scenarios import DIRECTORY, run_fixture


class ScenarioTests(unittest.TestCase):
    def test_frozen_trace_and_all_phase_wire_fixtures(self):
        actual, fixtures = run_fixture(json.loads((DIRECTORY / 'inputs.json').read_text()))
        self.assertEqual(actual, json.loads((DIRECTORY / 'trace.json').read_text()))
        self.assertEqual(fixtures, json.loads((DIRECTORY / 'wire_fixtures.json').read_text()))
        # Independent reconstruction uses only the frozen text/prefix/payload.
        for phase, fixture in fixtures.items():
            with self.subTest(phase=phase):
                text = fixture['canonical_header'].encode()
                header = json.loads(text)
                payload = bytes.fromhex(fixture['payload_hex'])
                prefix = bytes.fromhex(fixture['prefix_hex'])
                self.assertEqual(prefix, struct.pack('>Q', len(text)))
                self.assertEqual(text, json.dumps(header, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False).encode())
                self.assertEqual(header['payload_hash'], sha256(payload).hexdigest())
                self.assertEqual(header['payload_length'], len(payload))
                frame = prefix + text + payload
                self.assertEqual(len(frame), fixture['frame_bytes'])
                self.assertEqual(sha256(frame).hexdigest(), fixture['frame_sha256'])
        # Hand-counted schema-v1 two-round fixture: 2*(72) training payload
        # +24 snapshot payload +50,017 prefix/header/control bytes.
        self.assertEqual(actual['modeled_application_bytes']['total'], 50185)
        self.assertEqual(sum(actual['modeled_application_bytes']['message_count_by_phase'].values()), 92)

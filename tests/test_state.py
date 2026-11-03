import json
import unittest
from osp_diloco.manifest import canonical, digest
from osp_diloco.persistence import checkpoint, restore
from osp_diloco.protocol import Harness, ProtocolError
from test_round import tiny, endpoints


class StateTests(unittest.TestCase):
    def test_exact_boundary_roundtrip_and_uninterrupted_continuation(self):
        h = Harness(tiny())
        h.workers[0].a['pair'][0] = -0.0
        h.workers[2].a['pair'][1] = 0.125
        h.run_round(endpoints(h))
        saved = checkpoint(h)
        resumed = restore(saved)
        self.assertEqual(checkpoint(resumed), saved)
        for _ in range(2):
            h.run_round(endpoints(h)); resumed.run_round(endpoints(resumed))
        self.assertEqual(checkpoint(h), checkpoint(resumed))
        self.assertEqual(h.snapshot().tensors, resumed.snapshot().tensors)

    def test_partial_corrupt_mixed_and_nonfinite_state_rejected(self):
        h = Harness(tiny()); h.run_round(endpoints(h))
        saved = json.loads(checkpoint(h))
        for mutation in ('missing_file', 'missing_index', 'wrong_file_hash', 'extra_file', 'manifest',
                         'wrong_round', 'wrong_shape', 'nonowned', 'nonfinite', 'missing_moment', 'step', 'release'):
            data = json.loads(json.dumps(saved))
            state = data['files']['worker-0.json']
            if mutation == 'missing_file': del data['files']['worker-1.json']
            elif mutation == 'missing_index': del data['file_hashes']['worker-1.json']
            elif mutation == 'wrong_file_hash': data['file_hashes']['worker-0.json'] = '0' * 64
            elif mutation == 'extra_file': data['files']['worker-4.json'] = state
            elif mutation == 'manifest': del data['manifest']['aliases']
            elif mutation == 'wrong_round': state['round'] += 1
            elif mutation == 'wrong_shape': state['buffers']['x']['pair'] = '00000000'
            elif mutation == 'nonowned': state['buffers']['a']['single'] = '00000000'
            elif mutation == 'nonfinite': state['buffers']['a']['pair'] = '0000807f' * 3
            elif mutation == 'missing_moment': del state['buffers']['v']
            elif mutation == 'step': state['step'] += 1
            elif mutation == 'release': data['release_record']['workers'].pop()
            if mutation not in ('wrong_file_hash', 'missing_index'):
                data['file_hashes'] = {name: digest(value) for name, value in data['files'].items()}
            with self.subTest(mutation=mutation), self.assertRaises(ProtocolError): restore(canonical(data))

    def test_checkpoint_rejects_candidate_and_partial_install(self):
        for stage in ('local', 'prepared', 'commit'):
            h = Harness(tiny()); h.begin(endpoints(h))
            if stage != 'local': h.reduce()
            if stage == 'commit': h.prepare(); h.install((0,))
            with self.subTest(stage=stage), self.assertRaises(ProtocolError): checkpoint(h)

    def test_malformed_byte_lengths_and_noninteger_metadata_rejected(self):
        saved = json.loads(checkpoint(Harness(tiny())))
        for bad_hex in ('0', '00', '0000', '000000', 'xyz'):
            data = json.loads(json.dumps(saved))
            data['files']['worker-0.json']['buffers']['a']['pair'] = bad_hex
            data['file_hashes']['worker-0.json'] = digest(data['files']['worker-0.json'])
            with self.subTest(bad_hex=bad_hex), self.assertRaises(ProtocolError): restore(canonical(data))
        for key, value in [('round', True), ('round', 0.0), ('round', -1), ('queue_peak_bytes', True), ('queue_peak_bytes', -1)]:
            data = json.loads(json.dumps(saved))
            target = data if key == 'round' else data['accounting']
            target[key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ProtocolError): restore(canonical(data))

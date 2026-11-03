import socket
import threading
import unittest
import torch
from osp_training.messages import Endpoint


class Messages(unittest.TestCase):
    def test_real_socket_frame_count_and_tensor_ack(self):
        left, right = socket.socketpair()
        a, b = Endpoint('a', {'b': left}, 'run', 'manifest'), Endpoint('b', {'a': right}, 'run', 'manifest')
        result = []
        thread = threading.Thread(target=lambda: result.append(b.tensor_receive('a', 'DELTA', 'weight', 0, 2, [3], 3)))
        thread.start()
        a.tensor_send('b', 'DELTA', torch.tensor([1., 2., 3.]), 'weight', 0, 2, [3])
        thread.join(2)
        self.assertFalse(thread.is_alive())
        self.assertTrue(torch.equal(result[0], torch.tensor([1., 2., 3.])))
        self.assertEqual(a.payload['training_tensor'], 12)
        self.assertEqual(b.payload['training_tensor'], 0)
        self.assertEqual(sum(a.frames.values()) + sum(b.frames.values()), 2)
        # Frozen literal header fixture: 8-byte prefix + 304-byte header + 12 bytes.
        self.assertEqual(a.stats()['application_bytes'], 324)
        a.close(); b.close()

    def test_wrong_context_shape_nonfinite_and_future_rejected(self):
        for error in ('run', 'shape', 'nonfinite', 'future'):
            left, right = socket.socketpair()
            a = Endpoint('a', {'b': left}, 'other' if error == 'run' else 'run', 'manifest')
            b = Endpoint('b', {'a': right}, 'run', 'manifest')
            if error == 'future': a.round = 1
            tensor = torch.tensor([float('nan') if error == 'nonfinite' else 1.])
            a.send('b', 'DELTA', component='w', chunk=0, holders=2, shape=[2] if error == 'shape' else [1], payload=tensor.numpy().tobytes())
            with self.assertRaises(ValueError): b.tensor_receive('a', 'DELTA', 'w', 0, 2, [1], 1)
            a.close(); b.close()

    def test_identical_duplicate_is_acked_once_without_reapplication(self):
        left, right = socket.socketpair()
        a, b = Endpoint('a', {'b': left}, 'run', 'm'), Endpoint('b', {'a': right}, 'run', 'm')
        tensor = torch.tensor([2.]); results = []
        def receive():
            results.append(b.tensor_receive('a', 'DELTA', 'w', 0, 2, [1], 1).item())
            results.append(b.tensor_receive('a', 'DELTA', 'w', 1, 2, [1], 1).item())
        thread = threading.Thread(target=receive); thread.start()
        for chunk in (0, 0, 1): a.tensor_send('b', 'DELTA', tensor, 'w', chunk, 2, [1])
        thread.join(2)
        self.assertEqual(results, [2., 2.]); self.assertEqual(b.frames['retries'], 1)
        a.close(); b.close()

    def test_conflicting_duplicate_and_short_chunk_never_accepted(self):
        for conflict in (False, True):
            left, right = socket.socketpair()
            a, b = Endpoint('a', {'b': left}, 'run', 'm'), Endpoint('b', {'a': right}, 'run', 'm')
            if conflict:
                a.send('b', 'DELTA', component='w', chunk=0, holders=2, shape=[2], payload=torch.ones(2).numpy().tobytes())
                b.tensor_receive('a', 'DELTA', 'w', 0, 2, [2], 2); a.receive('b', 'ACK')
            a.send('b', 'DELTA', component='w', chunk=0, holders=2, shape=[2], payload=torch.zeros(2 if conflict else 1).numpy().tobytes())
            with self.assertRaises(ValueError): b.tensor_receive('a', 'DELTA', 'w', 0, 2, [2], 2)
            self.assertEqual(sum(b.frames.values()), int(conflict))
            a.close(); b.close()

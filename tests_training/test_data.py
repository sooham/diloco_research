import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
import torch
from osp_training.data import Stream, prepare
from osp_training.engine import canonical


class Data(unittest.TestCase):
    def test_equal_epoch_shuffle_and_worker_partition(self):
        stream = Stream('residual', 12)
        stream.n, stream.batch = 19, 2
        before = [stream.ids(1, i).tolist() for i in range(4)]
        after = [stream.ids(2, i).tolist() for i in range(4)]
        self.assertEqual(len(set(sum(before, []))), 8)
        self.assertEqual(len(set(sum(after, []))), 8)
        self.assertEqual(len(stream.permutations), 2)
        for i in range(4):
            self.assertEqual(after[i], stream.permutations[1][i::4][:2].tolist())
        same = Stream('residual', 12); same.n, same.batch = 19, 2
        self.assertEqual(after, [same.ids(2, i).tolist() for i in range(4)])
        self.assertEqual(stream.state()['dropped_segments_per_epoch'], 3)

    def test_utf8_rows_midpoint_shift_and_prefix(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            train = ['café', '', '漢字' * 200]
            validation = ['Aé' * 50000, 'B', 'C漢' * 50000, 'D']
            pq.write_table(pa.table({'text': train}), root / 'train.parquet')
            pq.write_table(pa.table({'text': validation}), root / 'validation.parquet')
            manifest, _ = prepare(root)
            self.assertEqual((root / 'train.bin').read_bytes(), '\n'.join(train).encode())
            self.assertEqual((root / 'tune.bin').read_bytes(), '\n'.join(validation[:2]).encode())
            self.assertEqual((root / 'monitor.bin').read_bytes(), '\n'.join(validation[2:]).encode())
            self.assertEqual(manifest['validation_midpoint_row'], 2)
            self.assertFalse((root / 'test.parquet').exists())
            stream = Stream('lm', 0, root)
            batches = list(stream.evaluation_batches('tune'))
            self.assertEqual(sum(y.numel() for _, y in batches), 131072)
            x, y = batches[0]
            self.assertTrue(torch.equal(x[:, 1:], y[:, :-1]))
            self.assertEqual(x[0, :3].tolist(), list('Aé'.encode()))
            with self.assertRaises(ValueError): list(stream.evaluation_batches('test'))
            (root / 'train.bin').write_bytes(b'corrupt')
            with self.assertRaises(ValueError): Stream('lm', 0, root)

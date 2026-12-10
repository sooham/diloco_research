"""View packed shards as one sequence, without copying or mapping every shard."""
from collections import OrderedDict
import numpy as np


class ShardedSegments:
    def __init__(self, root, files, dtype, length, max_open=8):
        self.root, self.dtype, self.length = root, np.dtype(dtype), length
        self.files = [part for part in files if part['tokens']]
        self.ends = np.cumsum([part['tokens'] for part in self.files], dtype=np.int64)
        self.count = int(self.ends[-1]) // length if len(self.ends) else 0
        self.maps, self.max_open = OrderedDict(), max_open

    def __len__(self):
        return self.count

    def _map(self, index):
        if index not in self.maps:
            part = self.files[index]
            self.maps[index] = np.memmap(self.root / part['path'], mode='r', dtype=self.dtype, shape=(part['tokens'],))
            if len(self.maps) > self.max_open:
                _, old = self.maps.popitem(last=False)
                old._mmap.close()
        self.maps.move_to_end(index)
        return self.maps[index]

    def __getitem__(self, indices):
        if isinstance(indices, slice):
            indices = np.arange(*indices.indices(self.count))
        indices = np.asarray(indices, dtype=np.int64)
        if indices.ndim != 1 or np.any(indices < 0) or np.any(indices >= self.count):
            raise IndexError('invalid corpus segment indices')
        result = np.empty((len(indices), self.length), dtype=self.dtype)
        for row, segment in enumerate(indices):
            position, written = int(segment) * self.length, 0
            while written < self.length:
                shard = int(np.searchsorted(self.ends, position, side='right'))
                beginning = int(self.ends[shard - 1]) if shard else 0
                count = min(self.length - written, int(self.ends[shard]) - position)
                result[row, written:written + count] = self._map(shard)[position - beginning:position - beginning + count]
                position, written = position + count, written + count
        return result

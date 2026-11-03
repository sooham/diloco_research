"""Storage inventory: numeric array bytes are not process RSS or host peak."""
import sys

BUFFERS = ('w', 'x', 'a', 'v', 'b', 'd', 'next_b')


def inventory(harness):
    reports = {}
    for i, worker in harness.workers.items():
        owned = {t.name for t in harness.manifest.owned(i)}
        arrays = [v for buffer in BUFFERS for v in getattr(worker, buffer).values()]
        by_buffer = {buffer: sum(v.itemsize * len(v) for v in getattr(worker, buffer).values())
                     for buffer in BUFFERS}
        reports[i] = {'by_buffer': by_buffer, 'numeric_bytes': sum(by_buffer.values()),
                      'array_object_bytes_shallow': sum(sys.getsizeof(v) for v in arrays),
                      'names_by_buffer': {buffer: list(getattr(worker, buffer)) for buffer in BUFFERS},
                      'nonowned_names': sorted({name for buffer in BUFFERS for name in getattr(worker, buffer)} - owned),
                      'all_buffers_distinct': len({id(v) for v in arrays}) == len(arrays)}
    return reports

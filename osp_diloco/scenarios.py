"""Reproduce the small frozen Phase 3 trace: python3 -m osp_diloco.scenarios."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import platform
import resource
import sys
import time
from .accounting import inventory
from .manifest import Manifest, Tensor, digest
from .persistence import checkpoint, restore, worker_state, runtime
from .protocol import Harness, ProtocolError
from .wire import decode

DIRECTORY = Path(__file__).resolve().parent.parent / 'research' / 'phase3'


def run_fixture(data):
    manifest = Manifest(tuple(Tensor(t['name'], tuple(t['shape']), tuple(t['holders']), t['initializer']) for t in data['tensors']),
                        tuple(sorted(data['aliases'].items())),
                        **{k: data[k] for k in ('run_id', 'seed', 'data_seed', 'H', 'eta', 'mu', 'chunk_bytes')})
    h = Harness(manifest)
    fixtures = {}

    def record(raw):
        header, payload = decode(raw)
        phase = header['phase']
        if phase not in fixtures:
            length = int.from_bytes(raw[:8], 'big')
            fixtures[phase] = {'prefix_hex': raw[:8].hex(), 'canonical_header': raw[8:8 + length].decode(),
                               'payload_hex': payload.hex(), 'frame_bytes': len(raw),
                               'frame_sha256': sha256(raw).hexdigest()}
        return [raw]

    record(h._frame('INIT', 0, 'coordinator', metadata={'hashes': h.workers[0].hashes()}))
    h.route = record

    def supplied(current):
        return {i: {name: [value - delta for value, delta in zip(values, data['deltas'][str(i)][name])]
                    for name, values in w.x.items()} for i, w in current.workers.items()}

    def boundary(current):
        return {'round': current.round, 'disposition': current.phase,
                'release_hash': digest(current.release_record),
                'workers': {str(i): {'round': w.round, 'step': w.step,
                                    'x': {name: list(v) for name, v in w.x.items()},
                                    'b': {name: list(v) for name, v in w.b.items()},
                                    'state_hash': digest(worker_state(w)), 'sent_bytes': current.sent[str(i)]}
                            for i, w in current.workers.items()}}

    boundaries = [boundary(h)]
    baseline_storage = inventory(h)
    staged_storage = None
    for _ in range(data['rounds']):
        h.begin(supplied(h))
        staged_storage = inventory(h)
        h.reduce(); h.prepare(); h.install(); h.release()
        boundaries.append(boundary(h))
    snapshot = h.snapshot()
    saved = checkpoint(h)
    assert checkpoint(restore(saved)) == saved
    by_phase = Counter()
    for event in h.events:
        if event['event'] == 'send': by_phase[event['phase']] += event['bytes']
    failures = {}
    for scenario in data['failure_scenarios']:
        failed = Harness(manifest)
        try:
            failed.begin(supplied(failed))
            if scenario == 'missing_delta':
                failed.route = lambda raw: [] if decode(raw)[0]['phase'] == 'DELTA' else [raw]
                failed.reduce()
            elif scenario == 'partial_install':
                failed.reduce(); failed.prepare(); failed.install((0,)); failed.release()
            elif scenario == 'coordinator_failure':
                failed.reduce(); failed.fail('coordinator failure')
            else:
                raise ValueError('unknown scenario')
        except ProtocolError as exc:
            failures[scenario] = dict(boundary(failed), reason=str(exc),
                                      total_sent_bytes=sum(failed.sent.values()))
        else:
            raise AssertionError('expected fail-stop did not occur')
    trace = {'input_hash': digest(data), 'runtime': runtime(), 'manifest': manifest.to_dict(),
             'manifest_hash': manifest.hash, 'counts': manifest.counts(), 'boundaries': boundaries,
             'snapshot': {'round': snapshot.round, 'tensors': {name: list(v) for name, v in snapshot.tensors.items()}},
             'modeled_application_bytes': {'total': sum(h.sent.values()), 'by_sender': dict(h.sent),
                                           'by_phase': dict(by_phase), 'tensor_payload_by_phase': dict(h.payloads),
                                           'message_count_by_phase': dict(h.messages)},
             'storage': {'boundary': baseline_storage, 'staged': staged_storage,
                         'max_single_transport_batch_or_delta_inbox_bytes': h.queue_peak_bytes,
                         'not_a_process_peak': True},
             'local_checkpoint': {'bytes': len(saved), 'sha256': sha256(saved).hexdigest(), 'network_bytes': 0},
             'failures': failures}
    # JSON key normalization makes in-memory output identical to a parsed file.
    return json.loads(json.dumps(trace)), fixtures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true', help='regenerate reviewed evidence after an intentional source/schema change')
    args = parser.parse_args()
    start = time.perf_counter()
    trace, fixtures = run_fixture(json.loads((DIRECTORY / 'inputs.json').read_text()))
    for name, value in [('trace.json', trace), ('wire_fixtures.json', fixtures)]:
        path = DIRECTORY / name
        if args.write:
            path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
        elif json.loads(path.read_text()) != value:
            raise SystemExit(name + ' differs; inspect changes before using --write')
    if args.write:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        report = {'elapsed_seconds': time.perf_counter() - start,
                  'process_peak_rss_bytes': rss if sys.platform == 'darwin' else rss * 1024,
                  'measurement': 'resource.getrusage(RUSAGE_SELF).ru_maxrss; includes interpreter, simulator, evaluator and test artifact generation',
                  'platform': platform.platform(), 'runtime': runtime(),
                  'accelerator_allocations_bytes': 0, 'host_unified_memory_peak': 'not measured',
                  'limits': 'One process diagnostic only; no training or distributed performance measurement.'}
        (DIRECTORY / 'resources.json').write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    print('Phase 3 trace and wire fixtures match; application bytes:', trace['modeled_application_bytes']['total'])


if __name__ == '__main__':
    main()

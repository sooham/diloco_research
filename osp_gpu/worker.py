"""One training process: execute commands and expose only released state."""
from hashlib import sha256
import os
from torch.nn.parallel import DistributedDataParallel

from .algorithms import local_steps, synchronize_round
from .checkpoint import restore_worker, save_worker
from .data import Stream
from .device import setup, memory
from .messages import CHUNK
from .state import Worker, hashes, state_hash, inventory, validate
from .transport import Endpoint, make_transport, counted_ddp_allreduce
from .utils import canonical


def worker_main(rank, peers, run_id, cfg, timeout, data_root, checkpoint, step, rendezvous, verified_data=None):
    workers = cfg['workers']
    endpoint = transport = None
    clean_stop = False
    try:
        setup(cfg['devices'][rank], cfg['attention_backend'])
        endpoint = Endpoint(workers[rank], peers, run_id, sha256(canonical(cfg)).hexdigest(),
                            timeout, device=cfg['devices'][rank])
        endpoint.round = step // cfg['H']
        worker = Worker(cfg, rank)
        stream = Stream.from_config(cfg, data_root, verified_data=verified_data)
        if stream.manifest['hash'] != cfg['data_hash']:
            raise ValueError('data identity changed')
        if checkpoint:
            restore_worker(worker, step, checkpoint)
        validate(worker, step)
        transport = make_transport(rank, cfg, endpoint, rendezvous, timeout)
        if cfg['gradient_backend'] == 'ddp':
            worker.training_model = DistributedDataParallel(worker.model,
                device_ids=[int(worker.device.split(':')[1])], broadcast_buffers=False)
            worker.training_model.register_comm_hook(transport, counted_ddp_allreduce)
        endpoint.send('coordinator', 'INIT', {'hashes': hashes(worker),
                      'shapes': {n: list(p.shape) for n, p in worker.params.items()}, 'pid': os.getpid()})
        phase, candidate, prepared = 'RELEASED', None, None
        while True:
            command, _ = endpoint.receive('coordinator', None)
            action = endpoint.last_phase
            if action == 'LOCAL':
                if phase != 'RELEASED':
                    raise ValueError('local work before release')
                phase = 'LOCAL'
                result = local_steps(worker, stream, step, command['count'])
                step = result['step']
                endpoint.send('coordinator', 'LOCAL_DONE', result)
            elif action == 'REDUCE':
                if phase != 'LOCAL':
                    raise ValueError('reduction before local work')
                candidate = synchronize_round(worker, transport)
                # PREPARED through INSTALLED exchange only metadata. Hash this
                # immutable candidate once, then independently verify at RELEASE.
                prepared = hashes(worker, candidate)
                phase = 'PREPARED'
                endpoint.send('coordinator', 'PREPARED', {'hashes': prepared})
            elif action == 'COMMIT':
                if phase != 'PREPARED' or command['hashes'] != prepared:
                    raise ValueError('candidate disagreement')
                phase = 'COMMIT'
                endpoint.send('coordinator', 'INSTALLED', {'hashes': prepared})
            elif action == 'RELEASE':
                if (phase != 'COMMIT' or command['workers'] != workers or
                        hashes(worker, candidate) != prepared or
                        any(command['hashes'].get(n) != h for n, h in prepared.items())):
                    raise ValueError('incomplete release')
                worker.release(candidate)
                candidate, prepared, phase = None, None, 'RELEASED'
                endpoint.send('coordinator', 'RELEASED', {'step': step})
                endpoint.round += 1
                endpoint.accepted.clear()
            elif action == 'EVALUATE':
                if phase != 'RELEASED' or any(command['hashes'].get(n) != h for n, h in hashes(worker).items()):
                    raise ValueError('unreleased snapshot')
                endpoint.accepted.clear()
                for name, holders in cfg['holders'].items():
                    if holders[0] != rank:
                        continue
                    request, _ = endpoint.receive('evaluator', 'SNAPSHOT_REQUEST')
                    source = worker.x[name] if worker.x else worker.params[name]
                    # The released snapshot was checked above and is checked again
                    # by the evaluator after assembly.
                    if request != {'component': name, 'hash': command['hashes'][name]['x']}:
                        raise ValueError('snapshot request mismatch')
                    flat = source.view(-1)
                    for chunk, start in enumerate(range(0, flat.numel(), CHUNK // 4)):
                        endpoint.tensor_send('evaluator', 'SNAPSHOT', flat[start:start + CHUNK // 4],
                                             name, chunk, len(holders), list(source.shape))
                endpoint.receive('evaluator', 'EVALUATION_DONE')
                endpoint.send('coordinator', 'EVALUATION_DONE')
            elif action == 'SAVE':
                if phase != 'RELEASED':
                    raise ValueError('partial checkpoint')
                endpoint.send('coordinator', 'SAVED', save_worker(worker, step, command['path']))
            elif action == 'INSPECT':
                if phase != 'RELEASED':
                    raise ValueError('inspection before release')
                validate(worker, step)
                endpoint.send('coordinator', 'INSPECTED', {
                    'state_hash': state_hash(worker), 'inventory': inventory(worker), 'clipped': worker.clipped,
                    'rss': memory(worker.device)['rss_peak_bytes'],
                    'stats': {**endpoint.stats(), 'collectives': transport.stats()},
                    'profile': memory(worker.device)})
            elif action == 'STOP':
                clean_stop = True
                break
            else:
                raise ValueError('unexpected worker command')
    finally:
        # A failed collective is fail-stop; the parent kills the whole process
        # group. Do not enter a potentially blocking cleanup collective then.
        if transport and clean_stop:
            transport.close()
        if endpoint:
            endpoint.close()

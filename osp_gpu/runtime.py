"""Process orchestration only: no model tensors or optimizer state in the parent.

The numerical code is in algorithms/state/worker; communication is in transport.
Configured worker processes and one separate evaluator share a complete-round barrier.
"""
from hashlib import sha256
import multiprocessing as mp
import math
import os
from pathlib import Path
import socket
import tempfile
import time

from .checkpoint import read_record
from .config import configuration
from .data import data_identity, validate_capacity
from .data_verification import verify_data
from .evaluation import evaluator_main
from .transport import Endpoint
from .utils import canonical
from .worker import worker_main


class ProcessTraining:
    def __init__(self, kind='residual', arm='R', seed=0, lr=.001, coverage=None, *,
                 run_id='fixture', data_root=None, concurrent=True, timeout=120,
                 checkpoint=None, on_spawn=None, compute_schedule=None, model_size='tiny',
                 devices=None, model=None, transport='socket', evaluation_device=None,
                 evaluation_segments=128, workers=4, assignment=None, dataset=None, batch_size=None,
                 evaluation_batch_size=None, shuffle_block_segments=None, optimizer=None,
                 lr_schedule=None, outer_optimizer=None, grad_clip_norm=1.0,
                 microbatch_size=None, precision='float32', attention_backend='math', gradient_backend='manual',
                 verified_data=None):
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError('timeout must be positive')
        if type(concurrent) is not bool:
            raise ValueError('concurrent must be boolean')
        self.timeout, self.closed = timeout, False
        self.cfg = configuration(kind, arm, seed, lr, coverage, compute_schedule, model_size, devices,
                                 model=model, transport=transport, evaluation_device=evaluation_device,
                                 evaluation_segments=evaluation_segments, workers=workers, assignment=assignment,
                                 dataset=dataset, batch_size=batch_size, evaluation_batch_size=evaluation_batch_size,
                                 shuffle_block_segments=shuffle_block_segments, optimizer=optimizer,
                                 lr_schedule=lr_schedule, outer_optimizer=outer_optimizer, grad_clip_norm=grad_clip_norm,
                                 microbatch_size=microbatch_size, precision=precision, attention_backend=attention_backend,
                                 gradient_backend=gradient_backend)
        if gradient_backend == 'ddp' and not concurrent:
            raise ValueError('DDP backward requires concurrent workers')
        if self.cfg['kind'] == 'lm' and verified_data is None:
            verified_data = verify_data(data_root, self.cfg['dataset'])
        self.cfg['data_hash'] = data_identity(self.cfg['kind'], data_root, model=self.cfg['model'], dataset=self.cfg['dataset'], verified=verified_data)
        validate_capacity(self.cfg, data_root, verified=verified_data)
        self.workers = self.cfg['workers']
        self.concurrent = concurrent
        self.step = self.round = self.snapshot_count = 0
        self.phase = 'STARTING'
        self.processes, self.children, self.release = [], {}, {}
        record = read_record(checkpoint, self.cfg) if checkpoint else None
        if record:
            self.step, self.round, self.snapshot_count = record['step'], record['round'], record['snapshot_count']
        self.rendezvous_dir = tempfile.TemporaryDirectory(prefix='osp-nccl-')
        rendezvous = Path(self.rendezvous_dir.name, 'store').as_uri()
        names = ['coordinator'] + self.workers + ['evaluator']
        endpoints = {name: {} for name in names}
        for index, name in enumerate(names):
            for peer in names[index + 1:]:
                left, right = socket.socketpair()
                endpoints[name][peer], endpoints[peer][name] = left, right
        self.endpoint = Endpoint('coordinator', endpoints['coordinator'], run_id,
                                 sha256(canonical(self.cfg)).hexdigest(), timeout)
        self.endpoint.round = self.round
        context = mp.get_context('spawn')
        try:
            for rank, name in enumerate(self.workers):
                process = context.Process(target=worker_main,
                    args=(rank, endpoints[name], run_id, self.cfg, timeout, data_root, checkpoint, self.step, rendezvous, verified_data))
                process.start()
                self.processes.append(process)
                if on_spawn:
                    on_spawn(process)
                for sock in endpoints[name].values():
                    sock.close()
            process = context.Process(target=evaluator_main,
                args=(endpoints['evaluator'], run_id, self.cfg, timeout, data_root, self.round, verified_data))
            process.start()
            self.processes.append(process)
            self.children['evaluator'] = process.pid
            if on_spawn:
                on_spawn(process)
            for sock in endpoints['evaluator'].values():
                sock.close()
            initial = {}
            for rank, peer in enumerate(self.workers):
                info, _ = self.endpoint.receive(peer, 'INIT')
                self.children[peer] = info['pid']
                expected = {n: shape for n, shape in self.cfg['shapes'].items() if rank in self.cfg['holders'][n]}
                if info['shapes'] != expected:
                    raise ValueError('worker construction differs from ownership manifest')
                initial[peer] = info['hashes']
            self.release = self.agree(initial)
            if record and record['release'] != self.release:
                raise ValueError('checkpoint release mismatch')
            self.phase = 'RELEASED'
            if record and record['state_hash'] != self.state_hash():
                raise ValueError('checkpoint full state hash mismatch')
        except BaseException:
            self.close(abort=True)
            raise
        finally:
            # Close even the unspawned children's descriptors on startup failure.
            for name in names[1:]:
                for sock in endpoints[name].values():
                    sock.close()

    def agree(self, values):
        if set(values) != set(self.workers):
            raise ValueError('missing or unexpected worker')
        for rank, peer in enumerate(self.workers):
            if set(values[peer]) != {n for n, hs in self.cfg['holders'].items() if rank in hs}:
                raise ValueError('candidate ownership mismatch')
        out = {}
        for n, hs in self.cfg['holders'].items():
            candidates = [values[self.workers[i]][n] for i in hs]
            if any(v != candidates[0] for v in candidates): raise ValueError('holder hash disagreement')
            out[n] = candidates[0]
        return out

    def advance(self):
        try:
            return self._advance()
        except BaseException:
            self.phase = 'FAILED'
            raise

    def _advance(self):
        if self.phase != 'RELEASED': raise ValueError('advance before release')
        self.phase = 'LOCAL'; results = {}
        if self.concurrent:
            for peer in self.workers: self.endpoint.send(peer, 'LOCAL', {'count': self.cfg['H']})
            for peer in self.workers: results[peer] = self.endpoint.receive(peer, 'LOCAL_DONE')[0]
        else:
            for peer in self.workers:
                self.endpoint.send(peer, 'LOCAL', {'count': self.cfg['H']})
                results[peer] = self.endpoint.receive(peer, 'LOCAL_DONE')[0]
        if any(r['step'] != self.step+self.cfg['H'] for r in results.values()): raise ValueError('worker step mismatch')
        before = time.monotonic()
        self.phase = 'REDUCE'
        for peer in self.workers: self.endpoint.send(peer, 'REDUCE')
        candidates = {peer: self.endpoint.receive(peer, 'PREPARED')[0]['hashes'] for peer in self.workers}
        release = self.agree(candidates); self.phase = 'PREPARED'
        for peer in self.workers: self.endpoint.send(peer, 'COMMIT', {'hashes': candidates[peer]})
        for peer in self.workers:
            if self.endpoint.receive(peer, 'INSTALLED')[0]['hashes'] != candidates[peer]: raise ValueError('installation disagreement')
        self.phase = 'COMMIT'
        for peer in self.workers + ['evaluator']: self.endpoint.send(peer, 'RELEASE', {'hashes': release, 'workers': self.workers})
        for peer in self.workers:
            if self.endpoint.receive(peer, 'RELEASED')[0]['step'] != self.step+self.cfg['H']: raise ValueError('release step mismatch')
        self.step += self.cfg['H']; self.round += 1; self.endpoint.round = self.round
        self.release = release; self.phase = 'RELEASED'
        return {'workers': results, 'synchronization_seconds': time.monotonic()-before}

    def evaluate(self, split):
        if self.phase != 'RELEASED': raise ValueError('evaluation before release')
        for peer in self.workers + ['evaluator']: self.endpoint.send(peer, 'EVALUATE', {'split': split, 'hashes': self.release})
        metrics, _ = self.endpoint.receive('evaluator', 'EVAL_RESULT')
        for peer in self.workers: self.endpoint.receive(peer, 'EVALUATION_DONE')
        self.snapshot_count += 1
        return dict(metrics['metrics'], step=self.step, split=split)

    def inspect(self):
        if self.phase != 'RELEASED': raise ValueError('inspection requires release')
        for peer in self.workers + ['evaluator']: self.endpoint.send(peer, 'INSPECT')
        self.last_inspection = {}
        for peer in self.workers + ['evaluator']:
            info, _ = self.endpoint.receive(peer, 'INSPECTED')
            # The sender's counters in this frame precede sending the frame itself.
            # Add its exact received serialized length, never an estimated header.
            stats = info['stats']; size = self.endpoint.last_received_size
            stats['application_bytes'] += size
            stats['by_category']['training_control'] = stats['by_category'].get('training_control', 0) + size
            stats['messages_by_category']['training_control'] = stats['messages_by_category'].get('training_control', 0) + 1
            stats['by_recipient']['coordinator'] = stats['by_recipient'].get('coordinator', 0) + size
            stats['max_single_frame_bytes'] = max(stats['max_single_frame_bytes'], size)
            self.last_inspection[peer] = info
        return self.last_inspection

    def state_hash(self, inspections=None):
        inspections = self.inspect() if inspections is None else inspections
        return sha256(canonical({'step': self.step, 'round': self.round,
                                 'states': [inspections[p]['state_hash'] for p in self.workers]})).hexdigest()

    def save(self, path, extra):
        if self.phase != 'RELEASED': raise ValueError('partial checkpoint')
        path = Path(path).resolve(); temp = path.with_name(path.name + '.partial')
        if path.exists(): raise FileExistsError(path)
        temp.mkdir(parents=True)
        for peer in self.workers: self.endpoint.send(peer, 'SAVE', {'path': str(temp)})
        files, states = {}, {}
        for peer in self.workers:
            info, _ = self.endpoint.receive(peer, 'SAVED')
            states[peer] = {'state_hash': info.pop('state_hash')}; name = info.pop('file'); files[name] = info
        record = {'format': 4, 'config': self.cfg, 'step': self.step, 'round': self.round,
                  'release': self.release, 'snapshot_count': self.snapshot_count,
                  'files': files, 'state_hash': self.state_hash(states), 'extra': extra}
        with (temp / 'complete.json').open('wb') as handle:
            handle.write(canonical(record)); handle.flush(); os.fsync(handle.fileno())
        fd = os.open(temp, os.O_RDONLY)
        try: os.fsync(fd)
        finally: os.close(fd)
        os.rename(temp, path)
        fd = os.open(path.parent, os.O_RDONLY)
        try: os.fsync(fd)
        finally: os.close(fd)
        return record

    def close(self, abort=False):
        if self.closed:
            return
        self.closed = True
        if not abort:
            for peer in self.workers + ['evaluator']:
                try: self.endpoint.send(peer, 'STOP')
                except (OSError, EOFError): pass
        deadline = time.monotonic() + (0 if abort else min(self.timeout, 15))
        for process in self.processes:
            process.join(max(0, deadline - time.monotonic()))
            if process.is_alive(): process.terminate(); process.join(2)
            if process.is_alive(): process.kill(); process.join()
        self.endpoint.close()
        self.rendezvous_dir.cleanup()
        if not abort and any(p.exitcode != 0 for p in self.processes):
            raise RuntimeError('worker or evaluator failed during shutdown')

    def __enter__(self): return self
    def __exit__(self, exc_type, exc_value, tb): self.close(abort=exc_type is not None)

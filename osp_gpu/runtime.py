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

from .checkpoint import read_record, verify_holders
from .config import configuration
from .data import data_identity, validate_capacity
from .data_verification import verify_data
from .evaluation import evaluator_main, monitor_range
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
                 verified_data=None, compile_ddp=False, fused_ce=False, ddp_monitor=False,
                 compile_local=False, parallel_monitor=False, research_metrics=False, checkpoint_layout='full'):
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
                                 gradient_backend=gradient_backend, compile_ddp=compile_ddp, fused_ce=fused_ce,
                                 ddp_monitor=ddp_monitor, compile_local=compile_local,
                                 parallel_monitor=parallel_monitor, research_metrics=research_metrics,
                                 checkpoint_layout=checkpoint_layout)
        if parallel_monitor and not concurrent:
            raise ValueError('parallel_monitor requires concurrent workers')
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
        self.processes, self.children = [], {}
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
            for rank, peer in enumerate(self.workers):
                info, _ = self.endpoint.receive(peer, 'INIT')
                self.children[peer] = info['pid']
                expected = {n: shape for n, shape in self.cfg['shapes'].items() if rank in self.cfg['holders'][n]}
                if info['shapes'] != expected:
                    raise ValueError('worker construction differs from ownership manifest')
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
        next_step = self.step + self.cfg['H']
        if any(r['step'] != next_step for r in results.values()):
            raise ValueError('worker step mismatch')
        before = time.monotonic()
        self.phase = 'REDUCE'
        for peer in self.workers: self.endpoint.send(peer, 'REDUCE')
        # Release only after every participant has finished its reduction.
        for peer in self.workers:
            phase = 'PREPARED_METRICS' if self.cfg.get('research_metrics') else 'PREPARED'
            info = self.endpoint.receive(peer, phase)[0]
            if 'diagnostics' in info:
                results[peer]['diagnostics'] = info['diagnostics']
            if info['step'] != next_step:
                raise ValueError('prepared step mismatch')
        self.phase = 'PREPARED'
        for peer in self.workers + ['evaluator']:
            self.endpoint.send(peer, 'RELEASE', {'step': next_step, 'workers': self.workers})
        for peer in self.workers:
            if self.endpoint.receive(peer, 'RELEASED')[0]['step'] != next_step:
                raise ValueError('release step mismatch')
        self.step = next_step
        self.round += 1
        self.endpoint.round = self.round
        self.phase = 'RELEASED'
        return {'workers': results, 'synchronization_seconds': time.monotonic()-before}

    def evaluate(self, split):
        if self.phase != 'RELEASED': raise ValueError('evaluation before release')
        if split == 'monitor' and (self.cfg.get('ddp_monitor') or self.cfg.get('parallel_monitor')):
            return self._parallel_monitor()
        for peer in self.workers + ['evaluator']:
            self.endpoint.send(peer, 'EVALUATE', {'split': split, 'step': self.step})
        metrics, _ = self.endpoint.receive('evaluator', 'EVAL_RESULT')
        for peer in self.workers: self.endpoint.receive(peer, 'EVALUATION_DONE')
        self.snapshot_count += 1
        return dict(metrics['metrics'], step=self.step, split=split)

    def _parallel_monitor(self):
        """Combine disjoint full-model loss sums at the released boundary."""
        start = time.monotonic()
        for peer in self.workers:
            self.endpoint.send(peer, 'EVALUATE', {'split': 'monitor', 'step': self.step})
        evaluator = self.cfg.get('monitor_rank')
        counts = []
        for rank in range(len(self.workers)):
            lo, hi = monitor_range(self.cfg, rank)
            counts.append((hi - lo) * self.cfg['model']['block_size'])
        total, targets, assembly = 0., 0, 0.
        local, full, extra = [], [], 0.
        for rank, peer in enumerate(self.workers):
            part = self.endpoint.receive(peer, 'EVAL_RESULT')[0]['metrics']
            count = counts[rank] if evaluator is None else (sum(counts) if rank == evaluator else 0)
            if (part['step'] != self.step or part['target_count'] != count
                    or not math.isfinite(part['loss_sum']) or (not count and part['loss_sum'] != 0)):
                raise ValueError('invalid DDP monitor result' if self.cfg.get('ddp_monitor')
                                 else 'invalid parallel monitor result')
            assembly = max(assembly, part.get('assembly_seconds', 0.))
            if rank == evaluator:
                slices = part['full_slices']
                if ([s['target_count'] for s in slices] != counts
                        or sum(s['loss_sum'] for s in slices) != part['loss_sum']):
                    raise ValueError('invalid reconstructed monitor slices')
                full = [s['loss_sum'] / s['target_count'] for s in slices]
            if evaluator is not None and self.cfg.get('research_metrics'):
                if (part['diagnostic_target_count'] != counts[rank]
                        or not math.isfinite(part['subnetwork_loss_sum'])):
                    raise ValueError('invalid subnetwork diagnostic slice')
                local.append(part['subnetwork_loss_sum'] / counts[rank])
                extra = max(extra, part['diagnostic_seconds'])
            total += part['loss_sum']
            targets += count
        loss = total / targets
        tokens = 'tokenizer' in self.cfg['dataset']
        diagnostic = {}
        device = ','.join(self.cfg['devices'])
        if evaluator is not None:
            self.snapshot_count += 1
            device = self.cfg['devices'][evaluator]
            diagnostic.update(monitor_rank=evaluator,
                              monitor_missing_blocks=[i for i, group in enumerate(self.cfg['block_holders'])
                                                      if evaluator not in group])
        if local:
            from .metrics import _forward_flops
            depths = [sum(i in group for group in self.cfg['block_holders']) for i in range(len(self.workers))]
            flops = sum(_forward_flops(self.cfg, n, depth) for n, depth in zip(counts, depths))
            diagnostic.update(subnetwork_slice_losses=local, full_slice_losses=full, diagnostic_seconds_max=extra,
                              diagnostic_target_count=sum(counts), estimated_diagnostic_flops=flops)
        return dict(step=self.step, split='monitor', loss=loss, target_count=targets, **diagnostic,
                    evaluation_seconds=time.monotonic() - start, assembly_seconds=assembly,
                    device=device, target_unit='token' if tokens else 'byte',
                    perplexity=math.exp(loss), bits_per_byte=None if tokens else loss / math.log(2))

    def inspect(self, *, include_state=False):
        if self.phase != 'RELEASED': raise ValueError('inspection requires release')
        for peer in self.workers + ['evaluator']:
            self.endpoint.send(peer, 'INSPECT', {'include_state': include_state})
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
        inspections = self.inspect(include_state=True) if inspections is None else inspections
        if any(inspections[p]['state_hash'] is None for p in self.workers):
            raise ValueError('state_hash requires inspect(include_state=True)')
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
        if self.cfg.get('checkpoint_layout'):
            verify_holders(self.cfg, states)
        record = {'format': 4, 'config': self.cfg, 'step': self.step, 'round': self.round,
                  'snapshot_count': self.snapshot_count,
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

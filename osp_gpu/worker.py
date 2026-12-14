"""One training process: execute commands and expose only released state."""
from hashlib import sha256
import os
import time
import torch
from torch.nn.parallel import DistributedDataParallel

from .algorithms import local_steps, synchronize_round
from .checkpoint import restore_worker, save_worker
from .data import Stream
from .device import setup, memory
from .evaluation import replica_monitor, local_monitor
from .messages import CHUNK
from .state import Worker, state_hash, inventory, validate
from .transport import Endpoint, make_transport, counted_ddp_allreduce
from .utils import canonical


class DDPObjective(torch.nn.Module):
    """Compile forward and cross-entropy together, keeping DDP and AdamW outside."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, tokens, targets):
        logits = self.model(tokens)
        return torch.nn.functional.cross_entropy(logits.flatten(0, 1), targets.reshape(-1))


class FusedLMObjective(torch.nn.Module):
    """Compile the owned Transformer blocks and keep the tiled loss outside Inductor."""
    def __init__(self, model, compile_features):
        super().__init__()
        from .fused_ce import fused_linear_ce
        self.model = model
        self.features = (torch.compile(model.forward_features, dynamic=False)
                         if compile_features else model.forward_features)
        self.loss = fused_linear_ce

    def forward(self, tokens, targets):
        return self.loss(self.features(tokens), self.model.head.weight, targets)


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
        if cfg.get('research_metrics'):
            from .diagnostics import CompileTimer
            compile_timer = CompileTimer()
        if cfg['gradient_backend'] == 'ddp':
            # Keep the original parameter identities for optimizer, snapshots and restart.
            module = worker.model
            if cfg.get('fused_ce'):
                module = FusedLMObjective(module, cfg.get('compile_ddp', False))
            elif cfg.get('compile_ddp'):
                module = torch.compile(DDPObjective(module), dynamic=False)
            worker.training_model = DistributedDataParallel(module,
                device_ids=[int(worker.device.split(':')[1])], broadcast_buffers=False)
            worker.training_model.register_comm_hook(transport, counted_ddp_allreduce)
        elif cfg.get('compile_local'):
            # Gradient and delta reductions remain in synchronize_round.
            worker.training_model = FusedLMObjective(worker.model, True)
        endpoint.send('coordinator', 'INIT', {
            'shapes': {n: list(p.shape) for n, p in worker.params.items()}, 'pid': os.getpid()})
        phase, candidate = 'RELEASED', None
        while True:
            command, _ = endpoint.receive('coordinator', None)
            action = endpoint.last_phase
            if action == 'LOCAL':
                if phase != 'RELEASED':
                    raise ValueError('local work before release')
                phase = 'LOCAL'
                previous_clips = worker.clipped
                result = local_steps(worker, stream, step, command['count'])
                step = result['step']
                local_end = time.monotonic()
                endpoint.send('coordinator', 'LOCAL_DONE', result)
            elif action == 'REDUCE':
                if phase != 'LOCAL':
                    raise ValueError('reduction before local work')
                wait = time.monotonic() - local_end
                candidate = synchronize_round(worker, transport)
                phase = 'PREPARED'
                if cfg.get('research_metrics'):
                    diagnostics = dict(wait_seconds=wait, clips=worker.clipped - previous_clips,
                                       cumulative_dynamo_seconds=compile_timer.seconds,
                                       global_gradient_norm=worker.sync_norm, norms=worker.changes)
                    endpoint.send('coordinator', 'PREPARED_METRICS', dict(step=step, diagnostics=diagnostics))
                else:
                    endpoint.send('coordinator', 'PREPARED', {'step': step})
            elif action == 'RELEASE':
                if phase != 'PREPARED' or command['workers'] != workers or command['step'] != step:
                    raise ValueError('incomplete release')
                worker.release(candidate)
                candidate, phase = None, 'RELEASED'
                endpoint.send('coordinator', 'RELEASED', {'step': step})
                endpoint.round += 1
                endpoint.accepted.clear()
            elif action == 'EVALUATE':
                if phase != 'RELEASED' or command['step'] != step:
                    raise ValueError('unreleased snapshot')
                if command['split'] == 'monitor' and (cfg.get('ddp_monitor') or cfg.get('parallel_monitor')):
                    metrics = (local_monitor(worker, stream, transport) if cfg.get('parallel_monitor')
                               else replica_monitor(worker.model, stream, cfg, rank))
                    endpoint.send('coordinator', 'EVAL_RESULT', {'metrics': {**metrics, 'step': step}})
                    continue
                # The evaluator is a separate process. It cannot use this rank's
                # cached activation buffers, even while the rank is paused.
                optimized = cfg.get('compile_ddp') or cfg.get('fused_ce') or cfg.get('compile_local')
                if optimized and worker.device == cfg['evaluation_device']:
                    torch.cuda.empty_cache()
                endpoint.accepted.clear()
                for name, holders in cfg['holders'].items():
                    if holders[0] != rank:
                        continue
                    request, _ = endpoint.receive('evaluator', 'SNAPSHOT_REQUEST')
                    source = worker.x[name] if worker.x else worker.params[name]
                    if request['component'] != name:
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
                    'state_hash': state_hash(worker) if command['include_state'] else None,
                    'inventory': inventory(worker), 'clipped': worker.clipped,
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

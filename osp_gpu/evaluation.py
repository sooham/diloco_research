"""Full-model evaluation at released boundaries.

The separate evaluator uses host-staged snapshots. For in-worker monitoring,
full replicas score disjoint slices. Only rank zero reconstructs a partial union.
"""
from hashlib import sha256
import math
import time
import torch
from torch.nn import functional as F

from .data import Stream
from .device import setup, memory, synchronize, autocast
from .messages import CHUNK
from .models import Model, make_model, parameter_map
from .transport import Endpoint
from .utils import canonical


def monitor_range(cfg, rank):
    """Contiguous, non-overlapping pieces of the original fixed monitor prefix."""
    n, workers = cfg['evaluation_segments'], cfg['num_workers']
    return n * rank // workers, n * (rank + 1) // workers


@torch.no_grad()
def local_monitor(worker, stream, transport):
    """Score the released union, never a subnetwork or an unsynchronized local iterate."""
    cfg, rank = worker.cfg, worker.worker_id
    if cfg['P_shared'] == cfg['P']:
        # Release has copied the synchronized weights into every reference.
        return replica_monitor(worker.model, stream, cfg, rank)

    start = time.monotonic()
    evaluator = cfg['monitor_rank']
    if rank == evaluator:
        # This temporary union has no optimizer and never replaces worker.model.
        with torch.device('meta'):
            full = Model(cfg['model'], 0, 1, num_workers=cfg['num_workers'])
        full.materialize(worker.device)
        full.requires_grad_(False)
        targets = parameter_map(full)
    source = worker.x or worker.params
    # The globally ordered manifest also fixes the order of sends and receives
    # for every rank pair. Skip transfers for all tensors already held locally.
    for name, holders in cfg['holders'].items():
        if evaluator in holders:
            if rank == evaluator:
                targets[name].copy_(source[name])
        elif rank == evaluator:
            transport.transfer_monitor(targets[name], holders[0])
        elif rank == holders[0]:
            transport.transfer_monitor(source[name].detach(), rank)
    synchronize(worker.device)
    assembly = time.monotonic() - start
    result = dict(loss_sum=0., target_count=0)
    if rank == evaluator:
        # Preserve the same monitor slices, batching and summation order as
        # full-coverage arms, all scored serially on this one device.
        slices = [replica_monitor(full, stream, cfg, rank, slice_rank=i)
                  for i in range(cfg['num_workers'])]
        del targets, full
        result['full_slices'] = slices
        result['loss_sum'] = sum(s['loss_sum'] for s in slices)
        result['target_count'] = sum(s['target_count'] for s in slices)
    if cfg.get('research_metrics'):
        # Score only this worker's diagnostic slice with its own subnetwork.
        started = time.monotonic()
        local = replica_monitor(worker.model, stream, cfg, rank)
        result.update(subnetwork_loss_sum=local['loss_sum'], diagnostic_target_count=local['target_count'],
                      diagnostic_seconds=time.monotonic() - started)
    return dict(result, assembly_seconds=assembly)


@torch.no_grad()
def replica_monitor(model, stream, cfg, rank, *, slice_rank=None):
    """Evaluate one monitor slice on rank's device, preserving the model's mode."""
    lo, hi = monitor_range(cfg, rank if slice_rank is None else slice_rank)
    device = cfg['devices'][rank]
    batches = stream.evaluation_batches('monitor', segments=hi, start_segment=lo)
    training = model.training
    model.eval()
    try:
        total = torch.zeros((), dtype=torch.float64, device=device)
        targets = 0
        fused = cfg.get('fused_ce') or cfg.get('parallel_monitor')
        if fused:
            from .fused_ce import monitor_nll_sum
        with autocast(cfg, device):
            for x, y in batches:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                if fused:
                    total.add_(monitor_nll_sum(model.forward_features(x), model.head.weight, y))
                else:
                    total.add_(F.cross_entropy(model(x).flatten(0, 1), y.reshape(-1), reduction='sum'))
                targets += y.numel()
        return {'loss_sum': total.item(), 'target_count': targets}
    finally:
        model.train(training)


@torch.no_grad()
def evaluation_loss(model, batches, cfg, device):
    """Accumulate batch sums in order, reading the device only at the split boundary."""
    loss_sum = torch.zeros((), dtype=torch.float64, device=device)
    targets = 0
    for x, y in batches:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with autocast(cfg, device):
            logits = model(x)
            loss_sum.add_(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction='sum'))
        targets += y.numel()
        del logits
    loss = loss_sum.item() / targets
    if not math.isfinite(loss):
        raise ValueError('nonfinite evaluation')
    return loss, targets


def evaluator_main(peers, run_id, cfg, timeout, data_root, start_round, verified_data=None):
    workers = cfg['workers']
    endpoint = None
    device = cfg['evaluation_device']
    try:
        setup(device, cfg['attention_backend'])
        endpoint = Endpoint('evaluator', peers, run_id, sha256(canonical(cfg)).hexdigest(), timeout, device=device)
        endpoint.round = start_round
        stream = Stream.from_config(cfg, data_root, verified_data=verified_data)
        if stream.manifest['hash'] != cfg['data_hash']:
            raise ValueError('evaluation data identity changed')
        while True:
            command, _ = endpoint.receive('coordinator', None)
            action = endpoint.last_phase
            if action == 'STOP':
                break
            if action == 'RELEASE':
                if command['workers'] != workers or command['step'] != (endpoint.round + 1) * cfg['H']:
                    raise ValueError('incomplete evaluator release')
                endpoint.round += 1
                continue
            if action == 'INSPECT':
                endpoint.send('coordinator', 'INSPECTED', {'state_hash': {}, 'inventory': {}, 'clipped': 0,
                              'rss': memory(device)['rss_peak_bytes'], 'stats': endpoint.stats(), 'profile': memory(device)})
                continue
            if action != 'EVALUATE' or command['step'] != endpoint.round * cfg['H']:
                raise ValueError('unexpected evaluator command')
            start = time.monotonic()
            endpoint.accepted.clear()
            full = make_model(cfg['model'], 0, 1, cfg['seed'], device=device, num_workers=cfg['num_workers']).eval()
            with torch.no_grad():
                for name, parameter in parameter_map(full).items():
                    holders = cfg['holders'][name]
                    peer = workers[holders[0]]
                    endpoint.send(peer, 'SNAPSHOT_REQUEST', {'component': name})
                    flat = parameter.view(-1)
                    for chunk, offset in enumerate(range(0, flat.numel(), CHUNK // 4)):
                        target = flat[offset:offset + CHUNK // 4]
                        incoming = endpoint.tensor_receive(peer, 'SNAPSHOT', name, chunk, len(holders),
                                                           list(parameter.shape), target.numel())
                        target.copy_(incoming)
                        del incoming
                synchronize(device)
                assembly_seconds = time.monotonic() - start
                batches = stream.evaluation_batches(command['split'], segments=cfg['evaluation_segments'])
                loss, targets = evaluation_loss(full, batches, cfg, device)
            seconds = time.monotonic() - start
            del full, parameter, flat, target
            if device != 'cpu':
                torch.cuda.empty_cache()
            for peer in workers:
                endpoint.send(peer, 'EVALUATION_DONE')
            endpoint.send('coordinator', 'EVAL_RESULT', {'metrics': {
                'loss': loss, 'target_count': targets, 'assembly_seconds': assembly_seconds,
                'evaluation_seconds': seconds,
                'bits_per_byte': loss / math.log(2) if cfg['kind'] == 'lm' and 'tokenizer' not in cfg['dataset'] else None,
                'perplexity': math.exp(loss) if cfg['kind'] == 'lm' else None,
                'target_unit': 'token' if 'tokenizer' in cfg['dataset'] else ('byte' if cfg['kind'] == 'lm' else 'label'),
                'device': device}})
    finally:
        if endpoint:
            endpoint.close()

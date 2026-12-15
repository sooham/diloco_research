"""Holder reductions, with socket reference and GPU-native NCCL implementations.

All ranks visit components in global-name order. NCCL groups are created once in
the same order everywhere; collectives finish before entering another group.
Control messages and separate-evaluator snapshots use bounded socket frames.
Partial monitoring sends missing weights directly to rank zero via NCCL.
"""
from collections import Counter
from datetime import timedelta
import math
import time
import torch
import torch.distributed as dist
from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import allreduce_hook

from .messages import Endpoint as FrameEndpoint, CHUNK
from .optim import clipping_info


def counted_ddp_allreduce(transport, bucket):
    """PyTorch's standard average hook, with submitted bucket volume recorded.

    This counts tensor operands, not physical PCIe/network bytes. DDP chooses
    bucket layout and may rebuild it after the first backward.
    """
    tensor = bucket.buffer()
    transport.operand_bytes += tensor.numel() * tensor.element_size()
    transport.calls += 1
    transport.count_size(tensor)
    return allreduce_hook(dist.group.WORLD, bucket)


class Endpoint(FrameEndpoint):
    """The frame protocol, with explicit device staging for tensor messages."""
    def __init__(self, *args, device='cpu', **kwargs):
        super().__init__(*args, **kwargs)
        self.device = device
        self.staging = {'d2h_tensor_bytes': 0, 'h2d_tensor_bytes': 0, 'seconds': 0.0}

    def tensor_send(self, peer, phase, tensor, *args):
        start = time.monotonic()
        host = tensor.detach().cpu()
        if tensor.device.type == 'cuda':
            self.staging['d2h_tensor_bytes'] += host.numel() * host.element_size()
            self.staging['seconds'] += time.monotonic() - start
        return super().tensor_send(peer, phase, host, *args)

    def tensor_receive(self, *args):
        host = super().tensor_receive(*args)
        start = time.monotonic()
        result = host.to(self.device)
        if self.device != 'cpu':
            # The blocking copy already completed on this stream.
            self.staging['h2d_tensor_bytes'] += host.numel() * host.element_size()
            self.staging['seconds'] += time.monotonic() - start
        return result

    def stats(self):
        return {**super().stats(), 'peer_tensor_staging': dict(self.staging)}


class SocketTransport:
    def __init__(self, rank, cfg, endpoint):
        self.rank, self.cfg, self.endpoint = rank, cfg, endpoint
        self.workers = cfg['workers']

    def mean(self, name, value, phase):
        holders = self.cfg['holders'][name]
        reducer = self.workers[holders[0]]
        flat, shape = value.view(-1), list(value.shape)
        for chunk, start in enumerate(range(0, flat.numel(), CHUNK // 4)):
            target = flat[start:start + CHUNK // 4]
            if self.rank == holders[0]:
                for rank in holders[1:]:
                    incoming = self.endpoint.tensor_receive(self.workers[rank], phase, name, chunk, len(holders), shape, target.numel())
                    target.add_(incoming)
                target.div_(len(holders))
                for rank in holders[1:]:
                    self.endpoint.tensor_send(self.workers[rank], 'MEAN', target, name, chunk, len(holders), shape)
            else:
                self.endpoint.tensor_send(reducer, phase, target, name, chunk, len(holders), shape)
                target.copy_(self.endpoint.tensor_receive(reducer, 'MEAN', name, chunk, len(holders), shape, target.numel()))
        return value

    def clipping_factor(self, squares):
        """Each unique tensor contributes once, from its first holder."""
        if squares and isinstance(next(iter(squares.values())), torch.Tensor):
            # Only socket transport needs JSON numbers. Transfer them in one batch.
            squares = dict(zip(squares, torch.stack(list(squares.values())).tolist()))
        if self.rank == 0:
            for rank in range(1, self.cfg['num_workers']):
                data, _ = self.endpoint.receive(self.workers[rank], 'NORM')
                expected = {n for n, hs in self.cfg['holders'].items() if hs[0] == rank}
                if set(data['squares']) != expected:
                    raise ValueError('invalid unique-norm contributors')
                squares.update(data['squares'])
            norm = math.sqrt(sum(squares[n] for n in self.cfg['holders']))
            info = clipping_info(norm, self.cfg.get('grad_clip_norm', 1.0))
            for peer in self.workers[1:]:
                self.endpoint.send(peer, 'FACTOR', info)
        else:
            self.endpoint.send(self.workers[0], 'NORM', {'squares': squares})
            info, _ = self.endpoint.receive(self.workers[0], 'FACTOR')
        if info != clipping_info(info['norm'], self.cfg.get('grad_clip_norm', 1.0)):
            raise ValueError('invalid clipping factor')
        return info

    def stats(self):
        return {'backend': 'socket', 'collective_operand_bytes': 0, 'collective_calls': 0,
                'physical_link_bytes': None}

    def close(self):
        pass


class NCCLTransport:
    def __init__(self, rank, cfg, rendezvous, timeout):
        self.rank, self.cfg = rank, cfg
        self.device = cfg['devices'][rank]
        self.operand_bytes = self.calls = 0
        self.monitor_bytes = self.monitor_calls = 0
        self.sizes = Counter()
        dist.init_process_group('nccl', init_method=rendezvous, rank=rank, world_size=cfg['num_workers'],
                                timeout=timedelta(seconds=timeout))
        all_ranks = tuple(range(cfg['num_workers']))
        self.groups = {all_ranks: dist.group.WORLD}
        for holders in sorted({tuple(hs) for hs in cfg['holders'].values()}):
            if holders != all_ranks:
                self.groups[holders] = dist.new_group(list(holders), timeout=timedelta(seconds=timeout))

    def count_size(self, tensor):
        if self.cfg.get('research_metrics'):
            self.sizes[str(tensor.numel() * tensor.element_size())] += 1

    def _sum(self, tensor, group):
        self.count_size(tensor)
        self.operand_bytes += tensor.numel() * tensor.element_size()
        self.calls += 1
        work = dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=group, async_op=True)
        # Order consumers and the next group on this stream without a device-wide barrier.
        work.wait()

    def transfer_monitor(self, tensor, owner):
        """Submit exactly one end of a missing tensor's owner-to-evaluator copy."""
        receiver = self.cfg['monitor_rank']
        if owner == receiver or self.rank not in (owner, receiver):
            raise ValueError('invalid monitor transfer ranks')
        if tensor.dtype != torch.float32 or not tensor.is_contiguous():
            raise ValueError('monitor transfer requires a contiguous FP32 tensor')
        if self.rank == receiver:
            dist.recv(tensor, src=owner)
        else:
            dist.send(tensor, dst=receiver)
        size = tensor.numel() * tensor.element_size()
        self.operand_bytes += size
        self.count_size(tensor)
        self.monitor_bytes += size
        self.calls += 1
        self.monitor_calls += 1

    def mean(self, name, value, phase):
        holders = tuple(self.cfg['holders'][name])
        if self.cfg.get('compile_local'):
            # Reduce directly in the existing gradient or delta storage.
            if len(holders) > 1:
                self._sum(value, self.groups[holders])
                value.div_(len(holders))
            return value
        if len(holders) > 1:
            # Bound communication buffers independently of the full tensor size.
            flat = value.view(-1)
            for start in range(0, flat.numel(), CHUNK // 4):
                self._sum(flat[start:start + CHUNK // 4], self.groups[holders])
        value.div_(len(holders))
        return value

    def clipping_factor(self, squares):
        # Preserve the per-rank summation order, including ranks with no unique tensors.
        total = torch.zeros((), dtype=torch.float64, device=self.device)
        for square in squares.values():
            total.add_(square)
        self._sum(total, dist.group.WORLD)
        norm = math.sqrt(total.item())
        if not math.isfinite(norm):
            raise ValueError('nonfinite gradient norm')
        return clipping_info(norm, self.cfg.get('grad_clip_norm', 1.0))

    def stats(self):
        # Operand volume is NOT an estimate of the NCCL algorithm's wire traffic.
        result = {'backend': 'nccl', 'collective_operand_bytes': self.operand_bytes,
                  'collective_calls': self.calls, 'physical_link_bytes': None}
        if self.cfg.get('research_metrics'):
            result['size_histogram'] = dict(self.sizes)
        if self.cfg.get('parallel_monitor'):
            receiving = self.rank == self.cfg.get('monitor_rank')
            result.update(monitor_operand_bytes=self.monitor_bytes, monitor_calls=self.monitor_calls,
                          monitor_receive_bytes=self.monitor_bytes if receiving else 0,
                          monitor_send_bytes=0 if receiving else self.monitor_bytes)
        return result

    def close(self):
        if dist.is_initialized():
            dist.destroy_process_group()


def make_transport(rank, cfg, endpoint, rendezvous, timeout):
    if cfg['transport'] == 'socket':
        return SocketTransport(rank, cfg, endpoint)
    return NCCLTransport(rank, cfg, rendezvous, timeout)

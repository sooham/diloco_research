"""Run with torchrun --standalone --nproc-per-node=4 on an otherwise idle host.

Measure a single pair at a time, then all ranks. Report logical tensor bytes
per second. Control barriers use CPU/Gloo and stay outside the timed region.
"""
import argparse
from itertools import combinations
import os
from pathlib import Path
from statistics import median

import torch
import torch.distributed as dist

from ..utils import write


def sample(action, repeats=9):
    for _ in range(3):
        action()
    torch.cuda.synchronize()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(repeats + 1)]
    events[0].record()
    for end in events[1:]:
        action()
        end.record()
    torch.cuda.synchronize()
    return [start.elapsed_time(end) for start, end in zip(events, events[1:])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('use a fresh output file')
    if int(os.environ['WORLD_SIZE']) != 4 or int(os.environ['LOCAL_WORLD_SIZE']) != 4:
        parser.error('use four local ranks')
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    dist.init_process_group('gloo')
    try:
        ranks = list(range(4))
        result = dict(torch=str(torch.__version__), nccl=torch.cuda.nccl.version(),
                      peer_access=[[None if i == j else torch.cuda.can_device_access_peer(i, j)
                                    for j in ranks] for i in ranks],
                      host_copy=[], allreduce=[])
        n = 256 * 2**20
        gpu = torch.zeros(n // 4, device='cuda', dtype=torch.float32)
        cpu = torch.zeros_like(gpu, device='cpu', pin_memory=True)
        for i in ranks:
            dist.barrier()
            measurement = [None]
            if i == rank:
                measurement[0] = dict(rank=i, size_bytes=n, affinity=sorted(os.sched_getaffinity(0)),
                                      h2d_ms=sample(lambda: gpu.copy_(cpu, non_blocking=True)),
                                      d2h_ms=sample(lambda: cpu.copy_(gpu, non_blocking=True)))
            dist.broadcast_object_list(measurement, src=i)
            result['host_copy'].append(measurement[0])
        for members in [*combinations(ranks, 2), tuple(ranks)]:
            group = dist.new_group(list(members), backend='nccl')
            for mib in (1, 32, 256):
                value = gpu[:mib * 2**18]
                dist.barrier()
                times = None
                if rank in members:
                    value.fill_(1)
                    dist.all_reduce(value, group=group)
                    if not torch.all(value == len(members)):
                        raise ValueError('all-reduce mismatch')
                    value.zero_()
                    times = sample(lambda: dist.all_reduce(value, group=group))
                by_rank = [None] * 4
                dist.all_gather_object(by_rank, times)
                worst = [max(t) for t in zip(*(by_rank[i] for i in members))]
                speed = mib * 2**20 / median(worst) / 1e6
                result['allreduce'].append(dict(ranks=members, mib=mib, max_rank_ms=worst,
                                               median_algorithm_GB_s=speed))
                if rank == 0:
                    print(members, mib, 'MiB', round(speed, 2), 'GB/s', flush=True)
            if rank in members:
                dist.destroy_process_group(group)
        if rank == 0:
            write(args.output, result)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()

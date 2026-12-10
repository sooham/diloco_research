"""Transport tests use synthetic tensors and mocked NCCL, never model modules."""
from concurrent.futures import ThreadPoolExecutor
import math
import socket
import unittest
from unittest.mock import patch
import torch
from osp_gpu.transport import Endpoint, SocketTransport, NCCLTransport


class Transport(unittest.TestCase):
    def test_holder_averages_and_unique_norm_for_variable_membership(self):
        for count in (1, 2, 3, 5):
            with self.subTest(workers=count):
                names = [f'worker-{rank}' for rank in range(count)]
                holders = {'a': list(range(count)), 'b': [count - 1], 'c': sorted({0, count - 1})}
                max_norm = {1: None, 2: .25, 3: 1.0, 5: 2.0}[count]
                cfg = {'workers': names, 'num_workers': count, 'holders': holders, 'grad_clip_norm': max_norm}
                peers = {name: {} for name in names}
                for i, name in enumerate(names):
                    for peer in names[i + 1:]:
                        peers[name][peer], peers[peer][name] = socket.socketpair()
                endpoints = [Endpoint(name, peers[name], 'tensor-fixture', 'manifest', timeout=3) for name in names]
                def reduce(rank):
                    transport = SocketTransport(rank, cfg, endpoints[rank])
                    means, squares = {}, {}
                    for name, ranks in holders.items():
                        if rank not in ranks:
                            continue
                        value = torch.full((2,), float(rank + 1))
                        means[name] = transport.mean(name, value, 'GRAD')
                        if rank == ranks[0]:
                            squares[name] = means[name].double().square().sum().item()
                    return means, transport.clipping_factor(squares)
                try:
                    with ThreadPoolExecutor(max_workers=count) as executor:
                        futures = [executor.submit(reduce, rank) for rank in range(count)]
                        results = [future.result(timeout=5) for future in futures]
                    expected = {name: sum(rank + 1 for rank in ranks) / len(ranks) for name, ranks in holders.items()}
                    norm = math.sqrt(sum(2 * mean * mean for mean in expected.values()))
                    for rank, (means, clipping) in enumerate(results):
                        self.assertEqual(set(means), {name for name, ranks in holders.items() if rank in ranks})
                        for name, value in means.items():
                            torch.testing.assert_close(value, torch.full((2,), expected[name]), rtol=0, atol=0)
                        self.assertEqual(clipping['norm'], norm)
                        self.assertEqual(clipping['factor'], 1. if max_norm is None else min(1., max_norm / (norm + 1e-6)))
                finally:
                    for endpoint in endpoints:
                        endpoint.close()

    def test_nccl_world_size_and_groups_are_configuration_driven(self):
        cfg = {'num_workers': 3, 'devices': ['cuda:0', 'cuda:1', 'cuda:2'],
               'holders': {'a': [0, 1, 2], 'b': [0, 2], 'c': [1], 'd': [0, 2]}}
        with patch('osp_gpu.transport.dist.init_process_group') as init, patch('osp_gpu.transport.dist.new_group') as group:
            transport = NCCLTransport(1, cfg, 'file:///not-used', 10)
        self.assertEqual(init.call_args.kwargs['world_size'], 3)
        self.assertEqual(init.call_args.kwargs['rank'], 1)
        self.assertEqual([call.args[0] for call in group.call_args_list], [[0, 2], [1]])
        self.assertEqual(set(transport.groups), {(0, 1, 2), (0, 2), (1,)})

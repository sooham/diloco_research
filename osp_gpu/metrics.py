"""Accounting at observation boundaries; socket bytes and NCCL operands differ."""
from collections import Counter
import math


_MONITOR_COUNTERS = ('monitor_operand_bytes', 'monitor_calls', 'monitor_send_bytes', 'monitor_receive_bytes')


def training_transfer_bytes(cfg, steps):
    """Modeled training payload at completed syncs, excluding all evaluation traffic.

    Each FP32 training tensor costs 2*(holders-1) copies. Synchronous
    optimizers also reduce a single FP64 squared norm over all workers.
    """
    norm = 0 if cfg['local_updates'] else 2 * (cfg['num_workers'] - 1) * 8
    return (cfg['socket_training_payload_bytes_per_round'] + norm) * (steps // cfg['H'])


def nccl_training_bytes_by_rank(cfg):
    """FP32 gradients or deltas submitted per round, plus the R/O FP64 norm."""
    volumes = [0 if cfg['local_updates'] else 8] * cfg['num_workers']
    for name, holders in cfg['holders'].items():
        if len(holders) == 1 and cfg['gradient_backend'] != 'ddp':
            continue
        size = 4 * math.prod(cfg['shapes'][name])
        for rank in holders:
            volumes[rank] += size
    return volumes


def communication(train, inspections):
    stats = [train.endpoint.stats()] + [value['stats'] for value in inspections.values()]
    categories, payload = Counter(), Counter()
    collectives = operands = staging_in = staging_out = 0
    for value in stats:
        categories.update(value['by_category'])
        payload.update(value['payload_by_category'])
        collectives += value.get('collectives', {}).get('collective_calls', 0)
        operands += value.get('collectives', {}).get('collective_operand_bytes', 0)
        staging = value.get('peer_tensor_staging', {})
        staging_in += staging.get('h2d_tensor_bytes', 0)
        staging_out += staging.get('d2h_tensor_bytes', 0)
    result = {'socket_application_bytes': sum(categories.values()), 'by_category': dict(categories),
            'payload_by_category': dict(payload), 'nccl_collective_operand_bytes': operands,
            'nccl_collective_calls': collectives, 'peer_h2d_bytes': staging_in, 'peer_d2h_bytes': staging_out,
            'physical_link_bytes': None}
    if train.cfg.get('research_metrics'):
        sizes = Counter()
        for item in stats:
            sizes.update(item.get('collectives', {}).get('size_histogram', {}))
        result['nccl_size_histogram'] = dict(sizes)
    if train.cfg.get('parallel_monitor'):
        # Historical aggregate NCCL counters include every submission, including
        # both endpoints of a point-to-point copy. One send models one payload.
        for key in _MONITOR_COUNTERS:
            result['nccl_' + key] = sum(v.get('collectives', {}).get(key, 0) for v in stats)
    result['nccl_training_operand_bytes'] = operands - result.get('nccl_monitor_operand_bytes', 0)
    return result


def add_communication(left, right):
    result = dict(right)
    if 'nccl_size_histogram' in right:
        sizes = Counter(left.get('nccl_size_histogram', {}))
        sizes.update(right['nccl_size_histogram'])
        result['nccl_size_histogram'] = dict(sizes)
    for key in ('by_category', 'payload_by_category'):
        counter = Counter(left.get(key, {}))
        counter.update(right[key])
        result[key] = dict(counter)
    for key in ('socket_application_bytes', 'nccl_collective_operand_bytes', 'nccl_collective_calls',
                'peer_h2d_bytes', 'peer_d2h_bytes'):
        result[key] = left.get(key, 0) + right[key]
    for counter in _MONITOR_COUNTERS:
        key = 'nccl_' + counter
        if key in left or key in right:
            result[key] = left.get(key, 0) + right.get(key, 0)
    result['nccl_training_operand_bytes'] = (result['nccl_collective_operand_bytes']
                                             - result.get('nccl_monitor_operand_bytes', 0))
    return result


def _forward_flops(cfg, targets, block_count):
    """Matrix FLOPs, including the full output projection and dense attention.

    Read the recorded weights so old GELU plans and rounded, packed SwiGLU
    widths are counted exactly as built. All global blocks share one shape.
    """
    shapes = cfg['shapes']
    block = 2 * sum(math.prod(shape) for name, shape in shapes.items()
                    if name.startswith('blocks.0.') and len(shape) == 2)
    if cfg['kind'] == 'lm':
        attention_width = shapes['blocks.0.proj.weight'][1]
        # Q @ K.T and attention @ V. The tied head is one output matmul.
        block += 4 * cfg['model']['block_size'] * attention_width
        other = 2 * math.prod(shapes['embedding.weight'])
    else:
        other = 2 * (math.prod(shapes['stem.weight']) + math.prod(shapes['head.weight']))
    return targets * (block_count * block + other)


def training_flops(cfg, steps):
    """Sum only inner updates and completed training rounds over all ranks.

    Validation and extra subnetwork passes have their own estimates. Neither
    changes the compute budget or the computation-based learning rate.
    """
    targets = cfg['batch_size'] * cfg['model'].get('block_size', 1)
    forward = sum(_forward_flops(cfg, targets, sum(rank in group for group in cfg['block_holders']))
                  for rank in range(cfg['num_workers']))
    # Sum over holders for local work, count unique parameters for global work.
    owned = sum(cfg['P_i'])
    per_step = 3 * forward + 16 * owned
    # Retain the project's optimizer and aggregation allowances. Charge the
    # latter once per completed round, avoiding per-step rounding at H > 1.
    per_round = 8 * owned + cfg['P'] if cfg['local_updates'] else owned + 4 * cfg['P']
    return steps * per_step + (steps // cfg['H']) * per_round


def training_flops_per_step(cfg):
    """Amortized integer estimate. Use training_flops for cumulative budgets."""
    return training_flops(cfg, cfg['H']) // cfg['H']


def evaluation_flops(cfg, targets):
    """Each target is scored by the complete model once, independent of placement."""
    return _forward_flops(cfg, targets, cfg['model']['n_layer'])

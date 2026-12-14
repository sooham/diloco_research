"""Accounting at observation boundaries; socket bytes and NCCL operands differ."""
from collections import Counter
import math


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
    if train.cfg.get('parallel_monitor'):
        # Included in the NCCL totals above, exposed separately for attribution.
        for key in ('monitor_operand_bytes', 'monitor_calls'):
            result['nccl_' + key] = sum(v.get('collectives', {}).get(key, 0) for v in stats)
    return result


def add_communication(left, right):
    result = dict(right)
    for key in ('by_category', 'payload_by_category'):
        counter = Counter(left.get(key, {}))
        counter.update(right[key])
        result[key] = dict(counter)
    for key in ('socket_application_bytes', 'nccl_collective_operand_bytes', 'nccl_collective_calls',
                'peer_h2d_bytes', 'peer_d2h_bytes'):
        result[key] = left.get(key, 0) + right[key]
    for key in ('nccl_monitor_operand_bytes', 'nccl_monitor_calls'):
        if key in left or key in right:
            result[key] = left.get(key, 0) + right.get(key, 0)
    return result


def training_flops_per_step(cfg):
    """Structural estimate, not hardware instructions or a speed prediction."""
    model, total = cfg['model'], 0
    d, expansion = model['n_embd'], model['mlp_ratio']
    for rank in range(cfg['num_workers']):
        blocks = len({n.split('.')[1] for n, hs in cfg['holders'].items() if n.startswith('blocks.') and rank in hs})
        if cfg['kind'] == 'lm':
            batch, time = cfg['batch_size'], model['block_size']
            attention = model['n_head'] * (model.get('head_dim') or d // model['n_head'])
            forward = blocks * (batch * time * (8 * d * attention + 4 * expansion * d * d)
                                + 4 * batch * time * time * attention)
            forward += 2 * batch * time * d * model['vocab_size']
        else:
            batch = cfg['batch_size']
            forward = blocks * 4 * batch * expansion * d * d
            forward += 2 * batch * (model['input_dim'] * d + d * model['output_dim'])
        total += 3 * forward + 16 * cfg['P_i'][rank]
    if cfg['local_updates']:
        total += sum(math.prod(cfg['shapes'][n]) * (8 * len(hs) + 1) / cfg['H'] for n, hs in cfg['holders'].items())
    else:
        total += sum(math.prod(cfg['shapes'][n]) * (len(hs) + 4) for n, hs in cfg['holders'].items())
    return int(total)


def evaluation_flops(cfg, targets):
    model = cfg['model']
    d, expansion = model['n_embd'], model['mlp_ratio']
    if cfg['kind'] == 'lm':
        attention = model['n_head'] * (model.get('head_dim') or d // model['n_head'])
        return int(targets * (model['n_layer'] * (8 * d * attention + 4 * expansion * d * d
                             + 4 * model['block_size'] * attention) + 2 * d * model['vocab_size']))
    return int(targets * (4 * model['n_layer'] * expansion * d * d + 2 * (model['input_dim'] * d + d * model['output_dim'])))

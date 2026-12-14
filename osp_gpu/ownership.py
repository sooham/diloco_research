"""Fixed-per-run block assignments and tensor metadata; no tensor allocation."""
from math import ceil, isfinite, prod

def worker_names(count):
    if type(count) is not int or count <= 0:
        raise ValueError('workers must be a positive integer')
    return [f'worker-{i}' for i in range(count)]


def assignment_for(n_layer, workers=4, coverage=0.5, assignment=None):
    """Return a canonical list of holder ranks for every global block.

    Coverage is a shorthand for ceil(coverage * workers) replicas of each
    non-shared block. Explicit assignments can be irregular. Input/output
    components remain shared. Every block must have at least one holder.
    """
    worker_names(workers)
    if type(n_layer) is not int or n_layer <= 0:
        raise ValueError('n_layer must be positive')
    if type(coverage) not in (int, float) or not isfinite(coverage) or not 0 < coverage <= 1:
        raise ValueError('coverage must be in (0, 1]')
    options = dict(assignment) if isinstance(assignment, dict) else {}
    if assignment is not None and not isinstance(assignment, dict):
        raise ValueError('assignment must be a dictionary')
    strategy = options.get('strategy', 'cyclic')
    all_ranks = list(range(workers))
    if strategy == 'full':
        if set(options) - {'strategy'}:
            raise ValueError('unknown full-assignment keys')
        return [all_ranks.copy() for _ in range(n_layer)]
    if strategy == 'explicit':
        if set(options) != {'strategy', 'block_holders'}:
            raise ValueError('explicit assignment requires only strategy and block_holders')
        holders = options['block_holders']
        if not isinstance(holders, list) or len(holders) != n_layer:
            raise ValueError('block_holders must have one list per block')
        for ranks in holders:
            if (not isinstance(ranks, list) or not ranks or
                    any(type(rank) is not int or rank not in range(workers) for rank in ranks) or
                    len(set(ranks)) != len(ranks)):
                raise ValueError('each block needs distinct, valid holder ranks')
        return [sorted(ranks) for ranks in holders]
    if strategy != 'cyclic' or set(options) - {'strategy', 'replicas', 'shared_blocks'}:
        raise ValueError('unknown assignment strategy or keys')
    shared = options.get('shared_blocks', sorted({0, n_layer - 1}))
    if (not isinstance(shared, list) or any(type(i) is not int or i not in range(n_layer) for i in shared)
            or len(set(shared)) != len(shared)):
        raise ValueError('shared_blocks must contain distinct valid block indices')
    replicas = options.get('replicas', ceil(coverage * workers))
    if type(replicas) is not int or not 1 <= replicas <= workers:
        raise ValueError('replicas must be between one and the worker count')
    holders, interior = [], 0
    for block in range(n_layer):
        if block in shared:
            holders.append(all_ranks.copy())
        else:
            holders.append([rank for rank in all_ranks if (interior - rank) % workers < replicas])
            interior += 1
    return holders


def cyclic_holders(block, coverage=0.5, n_layer=6, workers=4):
    """Historical call signature retained; generalized layouts use assignment_for."""
    holders = assignment_for(n_layer, workers, coverage)
    if type(block) is not int or block not in range(n_layer):
        raise ValueError('invalid block index')
    return tuple(holders[block])


def mlp_dimensions(config):
    """Return packed input-projection width and down-projection input width.

    Match three SwiGLU matrices to the two GELU matrices at the requested
    expansion. Round up to 128 channels for catalog models, 8 for tiny tests.
    """
    width = config['n_embd']
    hidden = config['mlp_ratio'] * width
    if config['kind'] == 'lm' and config.get('activation', 'swiglu') == 'swiglu':
        alignment = 128 if width >= 512 else 8
        hidden = ((2 * hidden + 3 * alignment - 1) // (3 * alignment)) * alignment
        return 2 * hidden, hidden
    return hidden, hidden


def parameter_shapes(config):
    """Describe unique tensors using the same global names as models.Model.

    This keeps the coordinator free of models, even meta-device models. Tests
    compare these declarations with actual module parameters on the chosen host.
    """
    shapes = {}
    width = config['n_embd']
    up, down = mlp_dimensions(config)
    bias = config.get('linear_bias', config['kind'] != 'lm')

    def linear(name, inputs, outputs):
        shapes[name + '.weight'] = [outputs, inputs]
        if bias:
            shapes[name + '.bias'] = [outputs]

    def norm(name):
        shapes[name + '.weight'] = [width]
        if config['kind'] != 'lm' or config.get('norm', 'rmsnorm') == 'layernorm':
            shapes[name + '.bias'] = [width]

    if config['kind'] == 'lm':
        shapes['embedding.weight'] = [config['vocab_size'], width]
        if config.get('position_encoding', 'rope') == 'learned':
            shapes['position.weight'] = [config['block_size'], width]
    else:
        linear('stem', config['input_dim'], width)
        linear('head', width, config['output_dim'])
    norm('norm')
    for block in range(config['n_layer']):
        prefix = f'blocks.{block}.'
        if config['kind'] == 'lm':
            norm(prefix + 'norm1')
            norm(prefix + 'norm2')
            attention = config['n_head'] * (config.get('head_dim') or width // config['n_head'])
            linear(prefix + 'qkv', width, 3 * attention)
            linear(prefix + 'proj', attention, width)
        else:
            norm(prefix + 'norm')
        linear(prefix + 'fc1', width, up)
        linear(prefix + 'fc2', down, width)
    return dict(sorted(shapes.items()))


def manifest(config, coverage, workers=4, assignment=None):
    block_holders = assignment_for(config['n_layer'], workers, coverage, assignment)
    shapes = parameter_shapes(config)
    holders = {name: block_holders[int(name.split('.')[1])].copy()
               if name.startswith('blocks.') else list(range(workers)) for name in shapes}
    counts = {name: prod(shape) for name, shape in shapes.items()}
    return {'shapes': shapes, 'holders': holders, 'block_holders': block_holders,
            'num_workers': workers, 'workers': worker_names(workers),
            'aliases': {'head.weight': 'embedding.weight'} if config['kind'] == 'lm' else {},
            'P': sum(counts.values()),
            'P_shared': sum(counts[n] for n, hs in holders.items() if len(hs) == workers),
            'P_i': [sum(counts[n] for n, hs in holders.items() if i in hs) for i in range(workers)],
            'socket_training_payload_bytes_per_round':
                8 * sum(counts[n] * (len(hs) - 1) for n, hs in holders.items())}

"""Resolve architecture, fixed worker assignment, data recipe, and run semantics."""
import math
import re
from .models import model_config
from .metrics import nccl_training_bytes_by_rank
from .ownership import manifest, worker_names
from .corpus import dataset_config
from .optim import optimizer_config, lr_schedule_config, outer_optimizer_config
from .utils import provenance


def experiment(arm, coverage=None):
    if arm in ('R', 'O'):
        family, interval = arm, 1
    else:
        match = re.fullmatch(r'([DCA])([1-9][0-9]*)', arm) if isinstance(arm, str) else None
        if match is None:
            raise ValueError('arm must be R, O, D<num>, C<num>, or A<num>; num is positive')
        family, interval = match[1], int(match[2])
    coverage = (1.0 if family in ('R', 'D') else 0.5) if coverage is None else coverage
    if type(coverage) not in (int, float) or not math.isfinite(coverage) or not 0 < coverage <= 1:
        raise ValueError('coverage must be in (0, 1]')
    if family in ('R', 'D') and coverage != 1:
        raise ValueError('R and D require full coverage')
    return {'arm': arm, 'family': family, 'H': interval, 'coverage': coverage,
            'local_updates': family in ('D', 'C', 'A'),
            'eta': 1.0 if family == 'A' else 0.7,
            'mu': 0.0 if family == 'A' else 0.9,
            'outer_momentum': family in ('D', 'C')}


def configuration(kind='residual', arm='R', seed=0, lr=.001, coverage=None,
                  compute_schedule=None, model_size='tiny', devices=None, *,
                  model=None, transport='socket', evaluation_device=None,
                  evaluation_segments=128, workers=4, assignment=None, dataset=None,
                  batch_size=None, evaluation_batch_size=None, shuffle_block_segments=None,
                  optimizer=None, lr_schedule=None, outer_optimizer=None, grad_clip_norm=1.0,
                  microbatch_size=None, precision='float32', attention_backend='math', gradient_backend='manual',
                  compile_ddp=False, fused_ce=False, ddp_monitor=False,
                  compile_local=False, parallel_monitor=False, research_metrics=False, checkpoint_layout='full'):
    """Resolve architecture and experiment settings for a fixed set of workers.

    Depth, residual width, context, batch sizes, workers, and fixed assignments
    can vary. Text corpora use bytes or an explicitly pinned tokenizer; context
    is a model property, never a dataset-preparation property.
    """
    if type(seed) is not int or type(lr) not in (int, float) or not math.isfinite(lr) or lr <= 0:
        raise ValueError('integer seed and positive finite learning rate required')
    worker_names(workers)
    if model is not None and not isinstance(model, dict):
        raise ValueError('model must be a dictionary')
    options = dict(model or {})
    options.setdefault('kind', kind)
    options.setdefault('model_size', model_size)
    architecture = model_config(**options)
    kind = architecture['kind']
    data_options = dataset_config(dataset, kind)
    vocabulary = data_options.get('tokenizer', {}).get('vocab_size', 256)
    if kind == 'lm' and architecture['vocab_size'] != vocabulary:
        raise ValueError('model vocabulary must equal dataset tokenizer vocabulary (256 for bytes)')
    if kind == 'residual' and architecture['output_dim'] < 2:
        raise ValueError('the synthetic classifier needs at least two classes')
    policy = experiment(arm, coverage)
    inner = optimizer_config(optimizer)
    schedule_options = lr_schedule_config(lr_schedule)
    outer = outer_optimizer_config(outer_optimizer, policy['family'])
    if outer is not None:
        policy.update(eta=outer['lr'], mu=outer['momentum'])
    if grad_clip_norm is not None and (type(grad_clip_norm) not in (int, float)
                                     or not math.isfinite(grad_clip_norm) or grad_clip_norm <= 0):
        raise ValueError('grad_clip_norm must be positive and finite or null')
    if assignment is not None and coverage is not None:
        raise ValueError('choose assignment or coverage, not both')
    ownership = manifest(architecture, policy['coverage'], workers, assignment)
    if assignment is not None and assignment.get('strategy') == 'explicit':
        # An explicit uniform assignment carries its own coverage. Do not
        # report the shorthand's default 0.5 for a 1/4 or 3/4 comparison.
        replication = {len(group) for group in ownership['block_holders']}
        if len(replication) == 1:
            policy['coverage'] = replication.pop() / workers
    if policy['family'] in ('R', 'D') and any(len(ranks) != workers for ranks in ownership['block_holders']):
        raise ValueError('R and D require every block on every worker')
    if devices is not None and not isinstance(devices, (list, tuple)):
        raise ValueError('devices must be a list')
    devices = list(devices) if devices is not None else ['cpu'] * workers
    valid_device = lambda d: isinstance(d, str) and (d == 'cpu' or re.fullmatch(r'cuda:[0-9]+', d))
    if len(devices) != workers or not all(valid_device(d) for d in devices):
        raise ValueError('devices must contain one explicit cpu or cuda:<index> per worker')
    if transport not in ('socket', 'nccl'):
        raise ValueError('transport must be socket or nccl')
    if transport == 'nccl' and (any(d == 'cpu' for d in devices) or
                                len({int(d.split(':')[1]) for d in devices}) != workers):
        raise ValueError('NCCL requires one distinct CUDA device per worker')
    if gradient_backend not in ('manual', 'ddp'):
        raise ValueError('gradient_backend must be manual or ddp')
    if gradient_backend == 'ddp' and (policy['family'] != 'R' or transport != 'nccl'):
        raise ValueError('DDP requires full-model R with NCCL')
    if type(compile_ddp) is not bool or (compile_ddp and (gradient_backend != 'ddp' or kind != 'lm')):
        raise ValueError('compile_ddp requires a boolean and is only available for native DDP language models')
    if compile_ddp:
        policy['compile_ddp'] = True
    if type(fused_ce) is not bool or (fused_ce and (
            gradient_backend != 'ddp' or kind != 'lm' or precision != 'bfloat16')):
        raise ValueError('fused_ce requires a boolean and a native BF16 DDP language model')
    if fused_ce:
        if architecture['vocab_size'] > 32768:
            raise ValueError('fused_ce supports vocabularies up to 32768')
        policy['fused_ce'] = True
    if type(ddp_monitor) is not bool or (ddp_monitor and (gradient_backend != 'ddp' or kind != 'lm')):
        raise ValueError('ddp_monitor requires native language-model DDP')
    if ddp_monitor:
        policy['ddp_monitor'] = True
    for name, enabled in (('compile_local', compile_local), ('parallel_monitor', parallel_monitor)):
        if type(enabled) is not bool:
            raise ValueError(name + ' must be a boolean')
        if enabled:
            if (policy['family'] not in ('D', 'O', 'C') or kind != 'lm' or transport != 'nccl'
                    or precision != 'bfloat16' or architecture['vocab_size'] > 32768):
                raise ValueError(name + ' requires a BF16 NCCL D/O/C language model with vocabulary <= 32768')
            policy[name] = True
    if type(research_metrics) is not bool or (research_metrics and not (parallel_monitor or ddp_monitor)):
        raise ValueError('research_metrics requires parallel LM monitoring')
    if research_metrics:
        policy['research_metrics'] = True
    if checkpoint_layout != 'full':
        if checkpoint_layout not in ('weights', 'shared') or not research_metrics:
            raise ValueError('compact checkpoints require research_metrics and weights or shared layout')
        policy['checkpoint_layout'] = checkpoint_layout
    if precision not in ('float32', 'bfloat16') or attention_backend not in ('math', 'flash'):
        raise ValueError('unsupported precision or attention backend')
    if attention_backend == 'flash' and (precision != 'bfloat16' or any(d == 'cpu' for d in devices)):
        raise ValueError('flash attention requires CUDA workers and bfloat16')
    evaluation_device = devices[0] if evaluation_device is None else evaluation_device
    if not valid_device(evaluation_device):
        raise ValueError('invalid evaluation device')
    if attention_backend == 'flash' and evaluation_device == 'cpu':
        raise ValueError('flash attention requires a CUDA evaluation device')
    batch_size = (2 if kind == 'lm' else 16) if batch_size is None else batch_size
    if microbatch_size is None:
        microbatch_size = min(8, batch_size) if kind == 'lm' and type(batch_size) is int else batch_size
    evaluation_batch_size = (16 if kind == 'lm' else 128) if evaluation_batch_size is None else evaluation_batch_size
    for name, value in [('batch_size', batch_size), ('microbatch_size', microbatch_size), ('evaluation_batch_size', evaluation_batch_size),
                         ('evaluation_segments', evaluation_segments)]:
        if type(value) is not int or value <= 0:
            raise ValueError(name + ' must be a positive integer')
    if microbatch_size > batch_size:
        raise ValueError('microbatch_size cannot exceed effective batch_size')
    if (ddp_monitor or parallel_monitor) and evaluation_segments < workers:
        raise ValueError('parallel evaluation needs a monitor segment for every rank')
    if shuffle_block_segments is not None and (type(shuffle_block_segments) is not int or shuffle_block_segments <= 0):
        raise ValueError('shuffle_block_segments must be a positive integer or null')
    if compute_schedule is not None:
        if not isinstance(compute_schedule, dict) or set(compute_schedule) != {'budget', 'per_step'} or any(
                type(v) is not int or v <= 0 for v in compute_schedule.values()):
            raise ValueError('invalid compute schedule')
        compute_schedule = dict(compute_schedule)
    if transport == 'nccl':
        volumes = nccl_training_bytes_by_rank({**ownership, **policy, 'gradient_backend': gradient_backend})
        ownership['nccl_training_operand_bytes_per_round'] = sum(volumes)
        # Only rank 0 reconstructs a partial union. Each absent FP32 tensor
        # crosses once, with one send operand and one receive operand.
        if parallel_monitor and ownership['P_shared'] < ownership['P']:
            policy['monitor_rank'] = 0
        missing = ownership['P'] - ownership['P_i'][0] if parallel_monitor else 0
        ownership['nccl_monitor_payload_bytes_per_evaluation'] = missing * 4
        ownership['nccl_monitor_operand_bytes_per_evaluation'] = missing * 8
    return {'format': 4, 'kind': kind, 'model': architecture, **policy, **ownership,
            'dataset': data_options, 'batch_size': batch_size, 'microbatch_size': microbatch_size,
            'precision': precision, 'attention_backend': attention_backend, 'gradient_backend': gradient_backend,
            'evaluation_batch_size': evaluation_batch_size, 'shuffle_block_segments': shuffle_block_segments,
            'seed': seed, 'lr': lr, 'optimizer': inner, 'lr_schedule': schedule_options,
            'outer_optimizer': outer, 'grad_clip_norm': grad_clip_norm,
            'compute_schedule': compute_schedule, 'devices': devices,
            'transport': transport, 'evaluation_device': evaluation_device,
            'evaluation_segments': evaluation_segments, 'dtype': 'float32', 'runtime_source': provenance()}

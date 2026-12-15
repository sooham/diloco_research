"""Supervised Stage A only. Tiny NCCL checks never contribute to calibration."""
from pathlib import Path
import sys
import torch

from ..checkpoint import verify_holders
from ..data import Stream
from ..data_verification import verify_data
from ..device import setup
from ..evaluation import evaluation_loss
from ..metrics import communication
from ..models import make_model, parameter_map
from ..run import resolve
from ..runtime import ProcessTraining
from ..transport import NCCLTransport
from ..utils import write
from .plan import P, read
from .analysis import reconcile
from .operations import check_monitor


def reductions(rank, rendezvous, cfg):
    setup(cfg['devices'][rank], 'flash')
    transport = NCCLTransport(rank, cfg, rendezvous, 120)
    try:
        for name, group in cfg['holders'].items():
            if rank in group:
                value = torch.full((3,), float(rank+1), device=cfg['devices'][rank])
                mean = transport.mean(name, value, 'DELTA')
                expected = sum(r+1 for r in group)/len(group)
                torch.testing.assert_close(mean, torch.full_like(mean, expected), rtol=0, atol=1e-6)
    finally:
        transport.close()


@torch.no_grad()
def independent_loss(cfg, path, data, verified):
    model = make_model(cfg['model'], device='cuda:0').eval()
    weights = {}
    for rank in range(4):
        state = torch.load(path / f'worker-{rank}.pt', map_location='cpu', weights_only=True)
        weights.update(state['parameters'])
    if set(weights) != set(parameter_map(model)):
        raise ValueError('incomplete reconstruction')
    for name, param in parameter_map(model).items():
        param.copy_(weights[name])
    stream = Stream.from_config(cfg, data, verified_data=verified)
    batches = stream.evaluation_batches('monitor', cfg['evaluation_segments'])
    return evaluation_loss(model, batches, cfg, 'cuda:0')[0]


def run(root):
    folder = root / 'runs/fixture'
    folder.mkdir(parents=True)
    results = {}
    for path in sorted((root / 'plans').glob('A-tiny-*.json')):
        spec, cfg, args = resolve(read(path))
        name = path.stem
        data = spec['data_root']
        verified = verify_data(data, spec['dataset'])
        partial = cfg['coverage'] < 1
        if partial:
            torch.multiprocessing.spawn(reductions, ((folder / name).as_uri(), cfg), nprocs=4)
        start = dict(**args, run_id=name, data_root=data, verified_data=verified)
        with ProcessTraining(**start) as train:
            initial = train.state_hash()
            check_monitor(cfg, train.evaluate('monitor'))
            if initial != train.state_hash():
                raise ValueError('step-zero monitor changed worker state')
            train.advance()
            if partial:
                checkpoint = folder / (name + '-mid')
                train.save(checkpoint, {})
                train.advance()
            pre_monitor = train.state_hash()
            metric = train.evaluate('monitor')
            check_monitor(cfg, metric)
            end = folder / (name + '-end')
            state = train.save(end, {})['state_hash']
            if state != pre_monitor:
                raise ValueError('monitor changed training state')
            inspected = train.inspect(include_state=True)
            verify_holders(cfg, inspected)
            counters = communication(train, inspected)
            reconcile(cfg, counters, train.round, 2)
        setup('cuda:0', 'flash')
        loss = independent_loss(cfg, end, data, verified)
        if abs(loss - metric['loss']) > P['stage_a']['assembly_loss_atol']:
            raise ValueError('monitor vs independent full model loss mismatch')
        if partial:
            with ProcessTraining(**start, checkpoint=checkpoint) as resumed:
                resumed.advance()
                if resumed.state_hash() != state:
                    raise ValueError('restart divergence')
        results[name] = dict(state_hash=state, state_unchanged=True,
                             monitor_rank=metric.get('monitor_rank'),
                             monitor_missing_blocks=metric.get('monitor_missing_blocks', []),
                             loss=metric['loss'], independent_loss=loss,
                             communication=counters, restart_checked=partial)
    d, c = (results['A-tiny-100-' + arm] for arm in ('D50', 'C50'))
    if (len(results) != 4 or d['state_hash'] != c['state_hash']
            or abs(d['loss']-c['loss']) > P['stage_a']['equivalence_atol']):
        raise ValueError('full coverage equivalence failed')
    write(folder / 'checks.json', results)


if __name__ == '__main__':
    run(Path(sys.argv[1]))

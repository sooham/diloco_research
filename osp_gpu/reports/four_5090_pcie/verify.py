"""Check saved measurements and print rates. No GPU, training data or tensor files required."""
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parent / 'evidence'


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify(path):
    ledger, report = read(path / 'ledger.json'), read(path / 'report.json')
    cfg = report['config']
    steps, skip = (200, 1) if cfg['arm'] == 'C50' else (8, 2)
    assert report['steps'] == steps and ledger['status'] == report['status'] == 'complete'
    assert ledger['spec'] == read(path / 'run.json')
    assert ledger['binding'] == report['binding'] and ledger['report_hash'] == digest(path / 'report.json')
    assert report['checkpoint_manifest_hash'] == digest(path / report['checkpoint'] / 'complete.json')
    assert [(e['step'], e['target_count']) for e in report['evaluations']] == [(0, 131072), (steps, 131072)]
    assert all(math.isfinite(e['loss']) for e in report['evaluations'])
    rows = [json.loads(s) for s in (path / 'rounds.jsonl').read_text().splitlines()]
    interval = cfg['H']
    assert [r['step'] for r in rows] == list(range(interval, steps + 1, interval))
    times = [r['round_wall_seconds'] for r in rows]
    assert math.isclose(sum(times), report['training_round_wall_seconds'])
    targets = cfg['batch_size'] * cfg['num_workers'] * cfg['model']['block_size'] * interval
    assert targets * len(rows) == report['training_targets']
    rate = targets / mean(times[skip:])
    summary = read(path / 'benchmark.json')
    assert math.isclose(rate, summary['training_targets_per_second'])
    # Every owned tensor in these assignments has at least two holders.
    # DDP additionally all-reduces one FP64 scalar per rank per update.
    assert min(map(len, cfg['holders'].values())) >= 2
    operands = 4 * sum(cfg['P_i']) + (8 * cfg['num_workers'] if cfg['arm'] == 'R' else 0)
    comm = report['communication']
    monitoring = comm.get('nccl_monitor_operand_bytes', 0)
    expected = 0 if cfg['arm'] == 'R' else (cfg['P'] - cfg['P_shared']) * 4 * cfg['num_workers'] * 2
    assert monitoring == expected
    assert comm['nccl_collective_operand_bytes'] - monitoring == operands * len(rows)
    peak = max(proc['cuda_peak_allocated'] for proc in report['resources'].values()) / 2**30
    loss = report['evaluations'][-1]['loss']
    print(f"{path.name:24s} {rate:9,.0f} tok/s  {peak:5.2f} GiB  loss {loss:.6f}  "
          f"rounds {sum(times):6.2f} s  supervised {ledger['seconds']:6.2f} s")
    return report, rate


def main():
    for label in ('150M', '400M', 'C50-150M', 'C50-400M'):
        before, baseline = verify(ROOT / f'stock-{label}')
        after, tuned = verify(ROOT / f'compiled-{label}')
        for key in ('training_targets', 'estimated_training_flops'):
            assert before[key] == after[key]
        a, b = before['config'], after['config']
        allowed = {'compile_ddp', 'fused_ce', 'compile_local', 'microbatch_size', 'runtime_source'}
        assert {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)} <= allowed
        assert (a['microbatch_size'], b['microbatch_size']) == (8, 16 if label == '400M' else 8)
        a, b = (cfg['runtime_source']['sources'] for cfg in (a, b))
        assert {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)} == {'state.py'}
        print(f'  throughput change {tuned / baseline - 1:+.1%}')


if __name__ == '__main__':
    main()

"""One monitored, capped CPU attempt per process. Artifacts are local."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import time
import traceback
import torch
from torch.nn import functional as F
from .budget import ROOT, Guard, reserve, finish, ledger, study_seconds, open_session, close_session, reconcile, resume_attempt
from .data import Stream, prepare
from .engine import Training, canonical, provenance


def flops_per_step(train):
    """Multiply-add=2; backward=2x matrix forward estimate, nonmatrix ops separate."""
    kind = train.config['kind']
    total = 0
    for w in train.workers:
        blocks = len(w.model.blocks)
        if kind == 'lm':
            b, t, d, ff = 2, 128, 128, 512
            # Includes full dense attention score/value matmuls (causal masking not halved).
            forward = blocks * (8*b*t*d*d + 4*b*t*d*ff + 4*b*t*t*d) + 2*b*t*d*256
        else:
            b, d = 16, 32
            forward = 2*b*16*d + blocks*4*b*d*64 + 2*b*d*2
        total += 3 * forward + 16 * sum(p.numel() for p in w.params.values())
    if not train.local_updates:
        total += sum((len(hs) + 3) * train.workers[hs[0]].params[n].numel() for n, hs in train.holders.items())
    else:
        total += sum((len(hs) * 8 + 1) * train.workers[hs[0]].params[n].numel() for n, hs in train.holders.items()) / train.H
    return total


def evaluate(train, stream, split, guard):
    start = time.monotonic()
    full = train.assemble()
    loss_sum = correct = targets = 0
    with torch.no_grad():
        for x, y in stream.evaluation_batches(split):
            guard.check()
            logits = full(x)
            loss_sum += F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction='sum').item()
            correct += (logits.argmax(-1) == y).sum().item()
            targets += y.numel()
    nll = loss_sum / targets
    if not math.isfinite(nll): raise ValueError('nonfinite evaluation')
    # Separate full six-block forward estimate, with same structural convention.
    if train.config['kind'] == 'lm':
        eval_flops = targets * (6*(8*128**2 + 4*128*512 + 4*128*128) + 2*128*256)
    else:
        eval_flops = targets * (2*16*32 + 6*4*32*64 + 2*32*2)
    return {'step': train.step, 'split': split, 'loss': nll, 'target_count': targets,
            'bits_per_byte': nll / math.log(2) if train.config['kind'] == 'lm' else None,
            'byte_perplexity': math.exp(nll) if train.config['kind'] == 'lm' else None,
            'accuracy': correct / targets if train.config['kind'] == 'residual' else None,
            'evaluation_seconds': time.monotonic() - start, 'estimated_forward_flops': eval_flops,
            'state_hash': train.state_hash()}



def rewind_report(report, restored_step):
    """Keep incurred evaluation costs, but discard metrics newer than durable state."""
    discarded = [e for e in report['evaluations'] if e['step'] > restored_step]
    report.setdefault('discarded_evaluations', []).extend(discarded)
    report['evaluations'] = [e for e in report['evaluations'] if e['step'] <= restored_step]


def validate_resume_report(report, checkpoint):
    """A durable checkpoint may precede its report write; do not invent lost costs."""
    published = report.get('last_checkpoint', {})
    if (published.get('step') != checkpoint['step']
            or published.get('state_hash') != checkpoint['state_hash']
            or report.get('steps_completed', -1) < checkpoint['step']
            or report.get('snapshot_count', -1) < checkpoint['snapshot_count']):
        raise ValueError('checkpoint/report skew: report does not cover durable checkpoint; attempt cannot resume')


def run(args, resume_id=None):
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)
    config = {k: getattr(args, k) for k in ('kind', 'stage', 'arm', 'steps', 'seed', 'lr', 'fixed')}
    prior = resume_attempt(resume_id) if resume_id else None
    attempt_id = resume_id or reserve(config)
    elapsed_offset = prior['previous_elapsed_seconds'] if prior else 0
    consumed = prior.get('consumed_steps', 0) if prior else 0
    start = time.monotonic() - elapsed_offset
    out = ROOT / '.phase4/runs' / attempt_id
    out.mkdir(parents=True, exist_ok=True)
    report_dir = ROOT / 'research/phase4/results'; report_dir.mkdir(exist_ok=True)
    report = {'id': attempt_id, 'config': config, 'status': 'failed', 'reason': '', 'steps_completed': 0,
              'elapsed_seconds': elapsed_offset, 'consumed_steps': consumed, 'evaluations': [], 'checkpoint_bytes_written': 0,
              'compute_seconds': 0, 'checkpoint_seconds': 0, 'evaluation_seconds': 0,
              'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
              'runtime_source': provenance()}
    report_path = report_dir / (attempt_id + '.json')
    old_resources = []
    if prior and report_path.exists():
        report = json.loads(report_path.read_text())
        old_resources = report.get('resources', [])
        report.update(status='failed', reason='', elapsed_seconds=elapsed_offset, consumed_steps=consumed)
    import shutil
    source_dir = out / 'source'
    if not source_dir.exists():
        source_dir.mkdir()
        for relative in provenance()['sources']:
            destination = source_dir / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / relative, destination)
    train = guard = stream = None
    try:
        guard = Guard(start, args.kind)
        # Conservative two-GiB forecast includes four models, Adam, evaluation/checkpoint scratch.
        if guard.samples[-1]['rss_bytes'] + 2*1024**3 >= 10*1024**3:
            raise MemoryError('preallocation forecast exceeds ten GiB')
        stream = Stream(args.kind, args.seed, ROOT / '.phase4/data', fixed=args.fixed)
        if prior:
            checkpoints = [p for p in out.glob('checkpoint-*') if (p / 'complete.json').is_file() and not p.name.endswith('.partial')]
            if not checkpoints: raise ValueError('interrupted before first complete checkpoint; cannot resume')
            checkpoint = max(checkpoints, key=lambda p: int(p.name.split('-')[-1]))
            validate_resume_report(report, json.loads((checkpoint / 'complete.json').read_text()))
            train, saved = Training.load(checkpoint)
            if saved['attempt_id'] != attempt_id: raise ValueError('checkpoint attempt mismatch')
            stream.restore(saved['data'])
            rewind_report(report, train.step)
            report['discarded_snapshot_count'] = report.get('snapshot_count', train.snapshot_count) - train.snapshot_count
            for partial in out.glob('checkpoint-*.partial'):
                report['checkpoint_bytes_written'] += sum(p.stat().st_size for p in partial.rglob('*') if p.is_file())
                shutil.rmtree(partial)
        else:
            train = Training(args.kind, args.arm, args.seed, args.lr)
        report['manifest'], report['data_manifest'] = train.manifest(), stream.manifest
        report['data_state'] = stream.state()
        if args.kind == 'lm' and args.stage == 'resource' and not prior:
            cursor = stream.state()
            x, _ = stream.next()[0]
            stream.restore(cursor)
            with torch.no_grad(), torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], with_flops=True, record_shapes=True) as prof:
                train.workers[0].model(x)
            matrix_flops = sum(e.flops for e in prof.key_averages() if e.key in ('aten::mm', 'aten::addmm'))
            expected_linear = len(train.workers[0].model.blocks) * (8*2*128*128**2 + 4*2*128*128*512) + 2*2*128*128*256
            if matrix_flops != expected_linear: raise ValueError('profiler major matrix FLOP mismatch')
            report['profiler_check'] = {'linear_forward_flops': matrix_flops, 'expected': expected_linear, 'attention_note': 'SDPA not included in profiler mm count; full score/value matrix terms retained structurally', 'profile_forward_seconds': sum(e.self_cpu_time_total for e in prof.key_averages()) / 1e6}
        report['estimated_flops_per_training_step'] = flops_per_step(train)
        report['flop_limitations'] = 'Matrix products exact structural counts; backward estimated 2x forward, Adam ~16 ops/parameter, aggregation estimated; LayerNorm/GELU/softmax/embedding/index/clip/nonfinite/hash/serialization operators not included. CPU time reported separately.'
        evaluation_splits = (['validation', 'fixed'] if args.fixed else ['validation']) if args.kind == 'residual' else (['tune'] if args.stage == 'tuning' else ['monitor'])
        # Resource pilots measure initialization plus one monitor prefix, not tuning evidence.
        for split in ([] if prior else evaluation_splits):
            result = evaluate(train, stream, split, guard); result['elapsed_seconds'] = time.monotonic() - start
            report['evaluations'].append(result); report['evaluation_seconds'] += result['evaluation_seconds']
        print(json.dumps({'id': attempt_id, 'step': 0, 'evaluations': report['evaluations'], 'P': train.manifest()['P']}), flush=True)
        with (out / 'steps.jsonl').open('a' if prior else 'w') as log:
            for _ in range(args.steps - train.step):
                guard.check()
                if report['consumed_steps'] >= args.steps: raise TimeoutError('attempt step allowance consumed, including discarded work')
                tick = time.monotonic()
                losses = train.advance(stream.next())
                duration = time.monotonic() - tick
                report['compute_seconds'] += duration
                log.write(json.dumps({'step': train.step, 'round': train.round, 'elapsed_seconds': time.monotonic()-start,
                                      'step_seconds': duration, 'worker_losses': losses, 'lr': train.workers[0].opt.param_groups[0]['lr']})+'\n')
                log.flush()
                report['steps_completed'] = train.step
                report['consumed_steps'] += 1
                if train.step % (64 if args.kind == 'residual' else 128) == 0 or train.step == args.steps:
                    train.validate_boundary()
                    if args.stage != 'resource':
                        for split in evaluation_splits:
                            result = evaluate(train, stream, split, guard); result['elapsed_seconds'] = time.monotonic()-start
                            report['evaluations'].append(result); report['evaluation_seconds'] += result['evaluation_seconds']
                    tick = time.monotonic()
                    path = out / f'checkpoint-{train.step}'
                    record = train.save(path, {'data': stream.state(), 'attempt_id': attempt_id, 'elapsed_seconds_before_write': time.monotonic()-start, 'consumed_steps': report['consumed_steps']})
                    checkpoint_bytes = sum(p.stat().st_size for p in path.iterdir())
                    report['checkpoint_bytes_written'] += checkpoint_bytes
                    report['checkpoint_seconds'] += time.monotonic()-tick
                    report['last_checkpoint'] = {'path': str(path.relative_to(ROOT)), 'state_hash': record['state_hash'], 'step': train.step, 'files': record['files'], 'bytes': checkpoint_bytes}
                    # Keep latest complete checkpoint; committed manifest retains hashes and I/O totals.
                    import shutil
                    for old in out.glob('checkpoint-*'):
                        if old != path: shutil.rmtree(old)
                    guard.check(force=True)
                    report['snapshot_count'] = train.snapshot_count + report.get('discarded_snapshot_count', 0)
                    report.update(status='running', elapsed_seconds=time.monotonic()-start, resources=old_resources + guard.samples)
                    report_path.write_text(json.dumps(report, indent=2, sort_keys=True)+'\n')
                    print(json.dumps({'id': attempt_id, 'step': train.step, 'elapsed_seconds': time.monotonic()-start,
                                      'last_eval': report['evaluations'][-1]['loss'], 'peak_rss': guard.samples[-1]['peak_process_rss_bytes']}), flush=True)
                    if getattr(args, 'stop_after', None) == train.step:
                        raise KeyboardInterrupt('requested stop at complete boundary')
        report['status'] = 'complete'
    except (TimeoutError, MemoryError) as exc:
        report['status'], report['reason'] = 'censored', str(exc)
        print(json.dumps({'id': attempt_id, 'status': 'censored', 'reason': str(exc)}), flush=True)
    except BaseException as exc:
        report['status'] = 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed'
        report['reason'] = type(exc).__name__ + ': ' + str(exc)
        traceback.print_exc()
    finally:
        report['elapsed_seconds'] = time.monotonic() - start
        if guard:
            report['resources'] = old_resources + guard.samples
            report['peak_process_rss_bytes'] = max(s['peak_process_rss_bytes'] for s in report['resources'])
            report['max_sampled_host_occupied_bytes'] = max(s['host_occupied_bytes'] for s in report['resources'])
        if train:
            report['boundary_tensor_inventory'] = train.inventory()
            report['clipped_steps_by_worker'] = [w.clipped for w in train.workers]
            report['rounds_completed'] = train.round
            report['logical_tensor_bytes'] = sum(p.numel()*4*2*len(train.holders[n]) for n, p in train.workers[0].params.items()) * train.round if args.arm != 'O' else sum(train.workers[hs[0]].params[n].numel()*4*2*len(hs) for n, hs in train.holders.items()) * train.round
            report['modeled_training_tensor_payload_bytes'] = train.manifest()['training_payload_bytes_per_round'] * train.round
            report['snapshot_count'] = train.snapshot_count + report.get('discarded_snapshot_count', 0)
            report['modeled_snapshot_payload_bytes'] = report['snapshot_count'] * train.manifest()['P'] * 4
            report['application_bytes'], report['wire_bytes'] = None, None
            report['communication_limit'] = 'Payload formulas only; headers, controls, scalar norms not implemented/measured here. All Phase5 comparisons must rerun baselines with the same actual transport/accounting as C.'
            report['training_target_exposures'] = report['consumed_steps'] * (1024 if args.kind == 'lm' else 64)
            report['estimated_training_flops'] = flops_per_step(train) * report['consumed_steps']
            report['estimated_evaluation_flops'] = sum(e['estimated_forward_flops'] for e in report['evaluations'] + report.get('discarded_evaluations', []))
        if stream:
            report['data_state'] = stream.state()
            report['unique_training_segments'] = stream.unique_segments(report['steps_completed'])
        from hashlib import sha256
        if (out / 'steps.jsonl').exists():
            report['step_log'] = {'path': str((out / 'steps.jsonl').relative_to(ROOT)), 'sha256': sha256((out / 'steps.jsonl').read_bytes()).hexdigest()}
        report['memory_limitations'] = 'One process holds four sequential workers plus evaluator; RSS includes runtime and observed scratch. Numeric boundary inventory excludes activation/scratch peaks. Host occupancy samples include unrelated applications. No concurrent/per-worker peak or memory-saving claim.'
        report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
        finish(attempt_id, report)
    return 0 if report['status'] == 'complete' else 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--close-session', action='store_true')
    parser.add_argument('--reconcile-id')
    parser.add_argument('--resume-id')
    parser.add_argument('--stop-after', type=int, choices=[64])
    parser.add_argument('--kind', choices=['residual', 'lm'], default='residual')
    parser.add_argument('--stage', choices=['sanity', 'resource', 'tuning', 'target'], default='sanity')
    parser.add_argument('--arm', choices=['R', 'O', 'D8', 'D32'], default='R')
    parser.add_argument('--steps', type=int, default=128)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--lr', type=float, choices=[.0003, .001], default=.001)
    parser.add_argument('--fixed', action='store_true')
    args = parser.parse_args()
    if args.close_session:
        print(json.dumps({'lm_charged_seconds': close_session()})); return 0
    if args.reconcile_id:
        print(json.dumps(reconcile(args.reconcile_id))); return 0
    if args.resume_id:
        with ledger() as data:
            attempt = next(a for a in data['attempts'] if a['id'] == args.resume_id)
        restored = argparse.Namespace(**{k: attempt[k] for k in ('kind', 'stage', 'arm', 'steps', 'seed', 'lr', 'fixed')})
        return run(restored, resume_id=args.resume_id)
    if args.prepare:
        open_session()
        guard = Guard(time.monotonic(), 'lm')
        manifest, seconds = prepare(ROOT / '.phase4/data')
        (ROOT / 'research/phase4/data_manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True)+'\n')
        guard.check(force=True)
        print(json.dumps({'preparation_seconds': seconds, 'manifest': manifest}), flush=True)
        return 0
    if args.stop_after is not None and args.kind != 'residual':
        parser.error('--stop-after is only a residual checkpoint verification')
    return run(args)


if __name__ == '__main__':
    raise SystemExit(main())

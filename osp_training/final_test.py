"""One official test evaluation of each preselected final checkpoint."""
import argparse
import json
import time
import torch
from .budget import ROOT, finish, open_session
from .data import prepare_test
from .engine import provenance
from .phase5 import communication, write
from .processes import ProcessTraining
from .resources import Monitor
from .study import DIRECTORY


def evaluate(attempt_id, *, flop_matched=False, target_quality=False):
    if flop_matched and target_quality: raise ValueError('select one study')
    directory, finish_run, study_check = DIRECTORY, finish, None
    if flop_matched:
        from . import flopmatch
        directory = flopmatch.DIRECTORY
    if target_quality:
        from . import targetstudy, targetbudget
        directory, finish_run, study_check = targetstudy.DIRECTORY, targetbudget.finish, targetbudget.check_time
    path = directory/'results'/f'{attempt_id}.json'
    report = json.loads(path.read_text()); cfg = report['config']
    frozen = targetstudy.check_test_selection(report) if target_quality else (flopmatch.check_test_selection(report) if flop_matched else json.loads((directory/'freeze.json').read_text()))
    expected_step = report['last_checkpoint']['step'] if target_quality else (flopmatch.allocation(cfg['arm'])['steps'] if flop_matched else 2048)
    if frozen['runtime_source'] != provenance() or report['runtime_source'] != provenance(): raise ValueError('test source/runtime differs from freeze/checkpoint')
    stages = ('targetquality',) if target_quality else (('flopmatch',) if flop_matched else ('confirmation', 'ablation', 'diagnosis'))
    if cfg['stage'] not in stages: raise ValueError('not a selected final evaluation arm')
    if report.get('test_status'): raise ValueError('test already attempted; no metric-based repeats')
    statuses = ('complete', 'censored', 'failed', 'interrupted') if target_quality else ('complete', 'censored')
    if report['status'] not in statuses or 'last_checkpoint' not in report: raise ValueError('no selected complete boundary')
    if report['status'] == 'complete' and report['last_checkpoint']['step'] != expected_step: raise ValueError('wrong selected endpoint')
    test_manifest = json.loads((ROOT/'.phase5/data/test_manifest.json').read_text())
    from hashlib import sha256
    if not (flop_matched or target_quality) and test_manifest['freeze_sha256'] != sha256((directory/'freeze.json').read_bytes()).hexdigest(): raise ValueError('test prepared for different freeze')
    if target_quality: targetbudget.begin_test(attempt_id)
    report['test_status'] = 'running'; write(path, report)
    original_elapsed = report['elapsed_seconds']; start = time.monotonic()-original_elapsed
    report['training_attempt_elapsed_seconds'] = original_elapsed
    monitor = train = None
    try:
        monitor = Monitor(start, study_check=study_check)
        train = ProcessTraining('lm', cfg['arm'], cfg['seed'], cfg['lr'], cfg['coverage'], run_id=attempt_id+'-test',
                                data_root=ROOT/'.phase4/data', checkpoint=ROOT/report['last_checkpoint']['path'], on_spawn=monitor.add,
                                compute_schedule=report['manifest'].get('compute_schedule'))
        if train.step != report['last_checkpoint']['step'] or train.state_hash() != report['last_checkpoint']['state_hash']: raise ValueError('selected checkpoint differs')
        result = train.evaluate('test'); inspection = train.inspect(); train.close()
        result.update(communication=communication(train, inspection), test_manifest=test_manifest,
                      complete_endpoint=train.step == expected_step and (not target_quality or targetstudy.to_quality(report) is not None),
                      elapsed_seconds_including_restart=time.monotonic()-start-original_elapsed,
                      estimated_forward_flops=result['target_count']*(6*(8*128**2+4*128*512+4*128*128)+2*128*256))
        report['test'] = result; report['test_status'] = 'complete'
        if flop_matched or target_quality:
            result.update(reuse_of_seen_holdout=True, addendum_freeze_sha256=report['freeze_sha256'])
    except BaseException as exc:
        report['test_status'], report['test_reason'] = 'failed', type(exc).__name__+': '+str(exc)
        if train: train.close(abort=True)
    finally:
        if monitor:
            try: monitor.close()
            except BaseException as exc: report['test_status'], report['test_reason'] = 'failed', type(exc).__name__+': '+str(exc)
        report['test_resources'] = monitor.samples if monitor else []
        report['elapsed_seconds'] = time.monotonic()-start
        report['end_to_end_including_final_test_seconds'] = report['elapsed_seconds']
        write(path, report); finish_run(attempt_id, report)
    return {'id': attempt_id, 'test_status': report['test_status'], 'loss': report.get('test', {}).get('loss'), 'reason': report.get('test_reason')}


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--prepare', action='store_true'); parser.add_argument('--id')
    args = parser.parse_args()
    torch.set_num_threads(2); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True); open_session()
    if args.prepare: result = prepare_test(ROOT/'.phase5/data', DIRECTORY/'freeze.json')
    elif args.id: result = evaluate(args.id)
    else: parser.error('--prepare or --id required')
    print(json.dumps(result), flush=True)


if __name__ == '__main__': main()

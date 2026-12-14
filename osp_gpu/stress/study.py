"""Sequential, gated commands. Computing selections never launches a model."""
from hashlib import sha256
import sys
import tarfile
import time

from .. import final_evaluation
from ..guard import supervise
from ..run import launch, resolve
from ..utils import file_hash, write
from . import analysis
from .data import prepare_study
from .operations import allocation, checked_report, hardware, project, space
from .plan import GPU, P, config_digest, confirmation, digest, freeze, profile, read


class Study:
    def __init__(self, root, specs, plan):
        self.root, self.specs, self.plan = root, specs, plan
        self.runs = root / 'runs'
        self.gates = root / 'gates'

    def attempt(self, name):
        return self.root / 'attempts' / (name + '.json')

    def completed(self, name):
        path = self.attempt(name)
        if not path.exists():
            return False
        record = read(path)
        if record['status'] != 'complete':
            raise ValueError(f'{name} incomplete, preserve the attempt and investigate before proceeding')
        return True

    def prepare(self, source, threads):
        if self.completed('prepare'):
            return self.prepared()
        if not (self.root / 'clock.json').exists():
            started = time.time()
            freeze(self.root / 'clock.json', dict(started=started, deadline=started+81540, matrix=digest(self.plan)))
        with allocation(self.root, 'prepare', 'prepare', 2700):
            space(self.root, sum(self.plan['checkpoint_bytes'].values()) + 2**30)
            data = prepare_study(source, self.specs['C9'], threads)
            freeze(self.gates / 'data.json', data)
            print(data)

    def prepared(self):
        if not self.completed('prepare') or read(self.root / 'clock.json')['matrix'] != digest(self.plan):
            raise ValueError('run stress-prepare with the frozen matrix first')
        stamp = read(self.gates / 'data.json')
        if stamp['hash'] != read(self.root / 'c4/manifest.json')['hash']:
            raise ValueError('prepared corpus changed')
        return stamp['hash']

    def report(self, name, spec, *, verify_files=False):
        if not self.completed(name):
            raise ValueError(f'{name} has not run')
        path = self.runs / name
        record = read(self.attempt(name))
        if (record['report'] != file_hash(path / 'report.json')
                or record['rounds'] != file_hash(path / 'rounds.jsonl')):
            raise ValueError(f'{name} records changed since completion')
        return checked_report(self.root, name, spec, self.prepared(), verify_files=verify_files)

    def train(self, bucket, name, spec):
        if self.completed(name):
            return self.report(name, spec)
        data_hash = self.prepared()
        counts = profile(resolve(spec)[1])
        space(self.root, counts['restart_estimate' if name.startswith('D-') else 'checkpoint_estimate'])
        path = self.runs / name
        with allocation(self.root, bucket, name, spec['run']['seconds'], telemetry=True) as item:
            item.update(config=config_digest(spec), hardware=hardware())
            freeze(self.gates / 'hardware.json', item['hardware'])
            result = launch(spec, output=path)
            if result['status'] != 'complete':
                raise RuntimeError(f"{name} incomplete: {result['reason'] or result['status']}")
            report = checked_report(self.root, name, spec, data_hash)
            item.update(report=file_hash(path / 'report.json'), rounds=file_hash(path / 'rounds.jsonl'),
                        binding=report['binding'], steps=report['steps'],
                        reason='attained' if report['quality_target_attained'] else 'step_cap')
        return report

    def stage_a(self):
        self.prepared()
        if not self.completed('fixture'):
            space(self.root, sum(self.plan['checkpoint_bytes'].values()))
            seconds = P['stage_a']['fixture_seconds']
            with allocation(self.root, 'a', 'fixture', seconds, telemetry=True) as item:
                item['hardware'] = hardware()
                freeze(self.gates / 'hardware.json', item['hardware'])
                result = supervise([sys.executable, '-m', 'osp_gpu.stress.fixture', str(self.root)],
                                   self.root / 'fixture.log', seconds, P['rss_bytes'])
                if result['exit_code'] or result['reason']:
                    raise RuntimeError(f'fixture incomplete, see fixture.log and {result}')
                item['checks'] = file_hash(self.runs / 'fixture/checks.json')
        if file_hash(self.runs / 'fixture/checks.json') != read(self.attempt('fixture'))['checks']:
            raise ValueError('fixture evidence changed')
        timing = {}
        for name, probe in self.plan['probes'].items():
            report = self.train('a', name, self.specs[name])
            timing[name] = project(self.root, name, probe, report, self.plan['screens'])
        freeze(self.gates / 'projections.json', timing)
        failed = [k for t in timing.values() for k, v in t['projected'].items() if not v['fits']]
        if failed:
            raise ValueError(f'throughput incompatible with {failed}, see gates/projections.json')
        freeze(self.gates / 'A.json', dict(matrix=digest(self.plan), projections=digest(timing),
                                          checks=read(self.attempt('fixture'))['checks']))

    def screens(self, stage, *, calibration=False):
        names = [name for name in self.plan['screens'] if name.startswith(stage)]
        return names[:3] if calibration else names

    def target(self, stage, *, create=False):
        path = self.gates / (stage + '-Q.json')
        if not create and not path.exists():
            raise ValueError(f'no frozen target for {stage}')
        reports = {n: self.report(n, self.specs[n]) for n in self.screens(stage, calibration=True)}
        target = analysis.calibrate(stage, reports)
        freeze(path, dict(target, reports={k: read(self.attempt(k))['report'] for k in reports}))
        return target['q']

    def screen(self, stage, *, calibration=False):
        self.prepared()
        if not (self.gates / 'A.json').exists():
            raise ValueError('Stage A correctness and throughput gate required')
        self.stage_a_check()
        if stage == 'C':
            self.screen_reports('B')  # A negative 150M result never vetoes C.
        names = self.screens(stage)
        for name in names[:3]:
            self.train(stage.lower(), name, self.specs[name])
        print(f"{stage} Q = {self.target(stage, create=True)}")
        if not calibration:
            for name in names[3:]:
                self.train(stage.lower(), name, self.specs[name])

    def stage_a_check(self):
        # Rebuild the gate without ever calling a launcher.
        checks = file_hash(self.runs / 'fixture/checks.json')
        timing = read(self.gates / 'projections.json')
        if (not self.completed('fixture') or read(self.attempt('fixture'))['checks'] != checks
                or read(self.gates / 'A.json') != dict(matrix=digest(self.plan), projections=digest(timing), checks=checks)):
            raise ValueError('invalid Stage A gate')
        for name, probe in self.plan['probes'].items():
            report = self.report(name, self.specs[name])
            if (timing[name] != project(self.root, name, probe, report, self.plan['screens'])
                    or not all(v['fits'] for v in timing[name]['projected'].values())):
                raise ValueError('probe evidence changed')

    def screen_reports(self, stage):
        self.target(stage)
        return {n: self.report(n, self.specs[n]) for n in self.screens(stage)}

    def selections(self, *, create=False):
        path = self.gates / 'selections.json'
        if not create and not path.exists():
            raise ValueError('freeze both selections with stress-select first')
        choices, jobs = {}, {}
        for stage in P['models']:
            reports = self.screen_reports(stage)
            q = self.target(stage)
            choice = analysis.select(stage, reports, q)
            batch = confirmation(self.specs, self.plan, stage, choice['winner'], q)
            choices[stage] = dict(choice, q=q, order=list(batch),
                                  reports={k: read(self.attempt(k))['report'] for k in reports})
            jobs.update(batch)
        freeze(path, dict(choices=choices, configs={k: config_digest(s) for k, s in jobs.items()}))
        for name, spec in jobs.items():
            file = self.root / 'confirmation' / (name + '.json')
            if create:
                freeze(file, spec)
            if file_hash(file) != config_digest(spec):
                raise ValueError('confirmation configuration changed')
        return choices, jobs

    def confirm(self, stage):
        choices, jobs = self.selections()
        if stage == 'C':
            for name in choices['B']['order']:
                self.report(name, jobs[name])
        if not choices[stage]['order']:
            print(f'{stage}: no combined configuration reached Q, no confirmation')
        for name in choices[stage]['order']:
            self.train('d-' + P['models'][stage]['scale'][:-1], name, jobs[name])

    def endpoints(self):
        _, jobs = self.selections()
        for name, spec in jobs.items():
            self.report(name, spec)
        return jobs

    def select_holdouts(self):
        jobs = self.endpoints()
        if not jobs:
            print('No eligible endpoints')
            return
        hashes = {}
        for name in jobs:
            key = 'select-' + name
            path = self.runs / name
            if not self.completed(key):
                with allocation(self.root, 'holdout', key, P['holdout_seconds']) as item:
                    selection = final_evaluation.select(path, GPU / 'STRESS.md', P['holdout_seconds'], P['rss_bytes'])
                    item['selection'] = selection['hash']
            hashes[name] = read(self.attempt(key))['selection']
        freeze(self.gates / 'holdouts.json', hashes)

    def holdouts(self):
        jobs = self.endpoints()
        if not jobs:
            return
        hashes = read(self.gates / 'holdouts.json')
        if set(hashes) != set(jobs):
            raise ValueError('select all endpoints before executing holdout')
        for name in jobs:
            key = 'holdout-' + name
            path = self.runs / name
            if self.completed(key):
                continue
            if (read(path / 'holdout/selection.json')['hash'] != hashes[name]
                    or read(self.attempt('select-' + name))['selection'] != hashes[name]):
                raise ValueError('holdout selection changed')
            with allocation(self.root, 'holdout', key, P['holdout_seconds'], telemetry=True) as item:
                freeze(self.gates / 'hardware.json', hardware())
                result = final_evaluation.launch(path)
                if result['status'] != 'complete':
                    raise RuntimeError(f'{name} holdout incomplete')
                item['report'] = file_hash(path / 'holdout/attempt/report.json')

    def holdout_loss(self, name):
        path = self.runs / name / 'holdout/attempt'
        report = read(path / 'report.json')
        ledger = read(path / 'ledger.json')
        expected = read(self.gates / 'holdouts.json')[name]
        if (report['status'] != 'complete' or not report['state_unchanged'] or ledger['status'] != 'complete'
                or ledger['binding'] != expected or report['selection']['hash'] != expected
                or ledger['report_hash'] != file_hash(path / 'report.json')
                or ledger['report_hash'] != read(self.attempt('holdout-' + name))['report']
                or report['metrics']['target_count'] != 524288 or report['metrics']['split'] != 'holdout'):
            raise ValueError('invalid holdout evidence')
        return report['metrics']['loss']

    def analyze(self):
        # Offline analysis can report partial evidence without authorizing another run.
        results = dict(attempts={p.stem: read(p) for p in (self.root / 'attempts').glob('*.json')})
        choices, jobs = self.selections() if (self.gates / 'selections.json').exists() else ({}, {})
        ready = {k for k, v in results['attempts'].items() if v['status'] == 'complete'}
        reports = {k: self.report(k, spec) for k, spec in jobs.items() if k in ready}
        held = {k: self.holdout_loss(k) for k in reports if 'holdout-' + k in ready}
        for stage in P['models']:
            section = results[stage] = dict(status='incomplete')
            if not set(self.screens(stage)) <= ready:
                continue
            q = self.target(stage)
            section.update(screening=analysis.screening(stage, self.screen_reports(stage), q), q=q)
            if stage in choices:
                section.update(analysis.decisions(stage, choices[stage]['winner'], q, reports, held))
        results['holdout_loss'] = held
        results['decision'] = analysis.study_decision(results['B']['status'], results['C']['status'])
        write(self.root / 'analysis.json', results)
        print({k: results[k]['status'] for k in P['models']})

    def export(self):
        """Verify checkpoint bytes in place. Package metadata and logs without duplicating tensors."""
        with allocation(self.root, 'export', 'export', 1440):
            self.analyze()
            jobs = self.selections()[1] if (self.gates / 'selections.json').exists() else {}
            for name, spec in {**self.specs, **jobs}.items():
                if self.attempt(name).exists() and read(self.attempt(name))['status'] == 'complete':
                    self.report(name, spec, verify_files=True)
            for record in (self.runs / 'fixture').glob('*/complete.json'):
                for name, data in read(record)['files'].items():
                    if file_hash(record.parent / name) != data['hash']:
                        raise ValueError(f'changed fixture checkpoint {record.parent / name}')
            files = [p for p in self.root.rglob('*') if p.is_file() and
                     p.suffix in ('.json', '.jsonl', '.txt', '.log') and p.name != 'export.json']
            contents = {str(p.relative_to(self.root)): p for p in files}
            contents.update({'source/'+key: GPU/key for key in self.plan['sources']})
            checksums = {name: file_hash(path) for name, path in contents.items()}
            write(self.root / 'sha256.json', checksums)
            contents['sha256.json'] = self.root / 'sha256.json'
            archive = self.root / 'evidence.tar.gz'
            with tarfile.open(archive, 'x:gz') as tar:
                for key, path in sorted(contents.items()):
                    tar.add(path, arcname=key)
            with tarfile.open(archive, 'r:gz') as tar:
                for member in tar:
                    if member.name in checksums:
                        with tar.extractfile(member) as stream:
                            if sha256(stream.read()).hexdigest() != checksums[member.name]:
                                raise ValueError(f'archive verification failed for {member.name}')
            checksum = file_hash(archive)
            write(self.root / 'archive.json', dict(path=archive.name, sha256=checksum))
            print(archive, checksum)

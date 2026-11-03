"""Whole-project RSS guard and explicitly sampled native allocator diagnostics."""
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import threading
import time
import torch
from .budget import CAP, Guard


class Monitor:
    def __init__(self, start, *, study_check=None):
        self.guard = Guard(start, 'lm', study_check=study_check); self.processes = []; self.samples = []
        self.error = None; self.stopping = threading.Event()
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def add(self, process):
        self.processes.append(process)
        if self.error:
            if process.is_alive(): process.terminate()
            raise self.error

    def loop(self):
        try:
            while not self.stopping.is_set():
                self.guard.check(force=True)
                pids = [os.getpid()] + [p.pid for p in self.processes if p.pid]
                output = subprocess.run(['ps', '-o', 'pid=,rss=', '-p', ','.join(map(str, pids))], capture_output=True, text=True, check=False).stdout
                rss = {row.split()[0]: int(row.split()[1])*1024 for row in output.splitlines() if len(row.split()) == 2}
                sample = dict(self.guard.samples[-1], process_rss_bytes=rss, aggregate_rss_upper_bound=sum(rss.values()))
                self.samples.append(sample)
                if sample['aggregate_rss_upper_bound'] >= CAP: raise MemoryError('10 GiB aggregate project RSS ceiling')
                self.stopping.wait(.5)
        except BaseException as exc:
            self.error = exc
            for process in self.processes:
                if process.is_alive(): process.terminate()

    def check(self):
        if self.error: raise self.error

    def close(self):
        self.stopping.set(); self.thread.join(5)
        self.check()


@contextmanager
def allocation_profile(root, label, measurements):
    if root is None:
        yield; return
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True) as profiler:
        yield
    path = root / f'{label}.json'
    profiler.export_chrome_trace(str(path))
    events = json.loads(path.read_bytes())['traceEvents']
    allocated = [e['args']['Total Allocated'] for e in events if e.get('name') == '[memory]' and e['args'].get('Device Type') == 0]
    measurements[label] = {'max_observed_native_cpu_allocator_bytes': max(allocated, default=0),
                           'memory_events': len(allocated), 'trace_bytes': path.stat().st_size,
                           'trace_sha256': sha256(path.read_bytes()).hexdigest()}

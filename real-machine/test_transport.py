"""Exercise the production controller protocol without importing vLLM."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pipe
import unittest

from coordinator import trial
from cases import build, config
from compare import verify, audit_dispatch
from protocol import send
from worker import serve


class Stub:
    def __init__(self):
        self.jobs = {}

    @property
    def active(self):
        return len(self.jobs)

    def reset(self):
        assert not self.jobs

    def add(self, key, prompt, count):
        self.jobs[key] = [len(prompt), 0, count]

    def snapshot(self):
        return dict(running=self.active, tokens=sum(n+i for n,i,_ in self.jobs.values()),
                    prefills=sum(i==0 for _,i,_ in self.jobs.values()),
                    prefill_tokens=sum(n for n,i,_ in self.jobs.values() if not i),
                    waiting=0, gpu_kv_usage=0.)

    def step(self):
        k = next(iter(self.jobs))
        n,i,m = self.jobs[k]
        self.jobs[k][1] += 1
        if i+1 == m:
            del self.jobs[k]
        return dict(scheduled={k:1 if i else n}, contexts={k:n+i-1 if i else 0},
                    prefill_ids=[] if i else [k], decode_ids=[k] if i else [],
                    emitted={k:1}, cached={} if i else {k:0}, finished=[k] if i+1==m else [],
                    preempted=[], step_ms=.01, **self.snapshot())


class TransportTest(unittest.TestCase):
    def test_all_frames(self):
        cfg = config()
        from dataclasses import replace
        rows, prompts = build("calibrate")
        rows = [replace(r, arrival_ms=0, output_tokens=i%3+1) for i,r in enumerate(rows[:8]) if r.input_tokens <= 8192]
        channels, peers = {}, []
        with ThreadPoolExecutor(4) as workers:
            for i in range(4):
                local, remote = Pipe()
                channels[divmod(i,2)] = local
                peers.append((remote, workers.submit(serve, Stub(), remote)))
            try:
                for case in ["calibrate-Cache-Cache","calibrate-Weighted-Fixed"]:
                    out = trial(case,7,cfg,channels,inputs=(rows,prompts))
                    checks = verify(out)
                    realized = [replace(r, arrival_ms=j["arrival"]) for r,j in zip(rows,out["jobs"])]
                    self.assertEqual(audit_dispatch(out,realized,cfg),len(rows))
                    self.assertEqual(checks["reports"], sum(1+r.output_tokens for r in rows))
            finally:
                for channel in channels.values():
                    send(channel,"stop")
                    channel.close()
                for remote,task in peers:
                    task.result(3)
                    remote.close()

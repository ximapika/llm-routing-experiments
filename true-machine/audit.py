"""Rebuild the two smoke-test policies from V1 events, independent of the live adapter."""
from __future__ import annotations

from collections import deque
from dataclasses import asdict

from simulator.matrix import CONTROL, REFERENCE
from simulator.observations import PrefixTable
from simulator.policies.base import Load
from simulator.policies.service.routing import choose_service
from simulator.simulation import Job, Service, uniform


def audit_dispatch(live, requests, cfg):
    """Hold step and arrival times fixed. Derive occupancy and original policy pulls afresh."""
    pair = live["traffic"], live["batching"]
    if pair not in (CONTROL, REFERENCE):
        return None
    seed, p = live["seed"], cfg.policy
    assert p.reported and p.estimated and p.report_ms > 0 and not p.report_delay_ms
    services = [Service(cfg, pair[1], seed) for _ in p.weights]
    buckets = pair == CONTROL
    idx = PrefixTable(len(services), p.prefix_ttl_ms, service=True)
    engines = [PrefixTable(len(s.engines), p.prefix_ttl_ms, service=False) for s in services]
    jobs = {}
    timeline = [(r.arrival_ms,1,i,r) for i,r in enumerate(requests)]
    timeline.extend((r["received_ms"],0,i,r) for i,r in enumerate(live["reports"]) if r["kind"]=="step")

    class Publish:
        def selected(self, job, loads):
            engines[job.service].publish(job.req, job.arrival, job.bucket)

    for now, arrival, _, row in sorted(timeline):
        if not arrival:
            s,i = row["service"],row["engine"]
            e = services[s].engines[i]
            for k,n in row["emitted"].items():
                j = jobs[k]
                assert (j.service,j.engine)==(s,i) and j.finish is None
                if not j.generated:
                    j.first = now
                j.generated += n
                if j.generated == j.req.output_tokens:
                    j.finish = now
            # Unacknowledged sends already hold a slot. Reconstruct the whole
            # ledger from the independently computed admissions and outputs.
            active = [j for j in jobs.values() if (j.service,j.engine)==(s,i) and j.finish is None]
            e.prefills = deque(j for j in active if not j.generated)
            e.decoders = [j for j in active if j.generated]
            e.tokens = sum(j.req.input_tokens+j.generated for j in active)
            e.prefill_tokens = sum(j.req.input_tokens for j in e.prefills)
            assert row["loads"] == dict(running=len(active), tokens=e.tokens, prefilling=len(e.prefills),
                prefill_tokens=e.prefill_tokens, queued=len(services[s].queues[i if buckets else 0]))
            services[s].drain(now)
            continue

        for srv in services:
            srv.drain(now)
        recorded = live["decisions"][row.request_id]
        cutoff = (now // p.report_ms) * p.report_ms
        # The independent sample scans actual admission and first-token times.
        sampled = [[0]*len(s.engines) for s in services]
        for j in jobs.values():
            if j.admitted is None or j.admitted > cutoff or (j.admitted==cutoff==j.arrival):
                continue
            if j.first is None or j.first > cutoff:
                sampled[j.service][j.engine] += 1
        assert (recorded["sampled_ms"],recorded["service_prefills"]) == (cutoff,sampled)
        queues = [[len(q) for q in s.queues] for s in services]
        assert recorded["service_queues"] == queues
        hits = idx.lookup(row,now) if buckets else [0.]*len(services)
        assert recorded["service_hits"] == hits
        groups = [[Load(e.running,e.tokens,sampled[s][i],e.prefill_tokens,queues[s][i if buckets else 0],
                        hits[s]) for i,e in enumerate(srv.engines)] for s,srv in enumerate(services)]
        sid = choose_service(pair[0],row,groups,p,uniform(seed,row,"service"),{})
        assert sid == recorded["service"]
        loads = groups[sid]
        service = services[sid]
        if buckets:
            idx.publish(row,now,sid)
            ratios = engines[sid].lookup(row,now)
            loads = [Load(e.running,e.tokens,len(e.prefills),e.prefill_tokens,queues[sid][i],
                          ratios[i]) for i,e in enumerate(service.engines)]
        assert [asdict(x) for x in loads] == recorded["engine_loads"]
        j = jobs[row.request_id] = Job(row,now,sid)
        service.enqueue(j, loads, Publish())
        assert j.bucket == recorded["bucket"]
        service.drain(now)

    for r in live["jobs"]:
        j = jobs[r["request_id"]]
        for key in ("service","bucket","engine","admitted","first","finish","generated"):
            assert getattr(j,key)==r[key], (j.req.request_id,key,getattr(j,key),r[key])
    return len(jobs)

"""Open-loop arrivals, service queues and non-preemptible per-engine kernels."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
import heapq
import math

from typing import TYPE_CHECKING

from .constants import CACHE_TOKENS
from .observations import Observations
from .policies import engine as engine_policy, service as service_policy
from .policies.base import PolicyConfig
from .policies.engine import admission
from .policies.engine.pd_prefill import PDPlacement
from .policies.engine.selection import choose_bucket
from .policies.service.routing import observe_prefill

if TYPE_CHECKING:
    from .frontier_cache import PageRequest


@dataclass(frozen=True)
class Config:
    policy: PolicyConfig = PolicyConfig()
    engines_per_service: int = 4
    cache_tokens: int = CACHE_TOKENS
    request_limit: int = 32
    token_limit: int = 512_000
    steal_after: int = 2
    slo_ttft_ms: float = 2000
    slo_tpot_ms: float = 100
    # This is an engine execution option, independent of the routing policy.
    multi_prefill: bool = False

    def __post_init__(self):
        if not isinstance(self.multi_prefill, bool) or (self.multi_prefill and self.request_limit > 32):
            raise ValueError("multi_prefill requires a boolean flag and at most 32 concurrent requests")
        if (min(self.engines_per_service, self.request_limit, self.token_limit) < 1
                or min(self.cache_tokens, self.steal_after) < 0
                or not all(math.isfinite(s) and s > 0 for s in (self.slo_ttft_ms, self.slo_tpot_ms))):
            raise ValueError("invalid engine, capacity, stealing or SLO settings")


@dataclass
class Job:
    req: PageRequest
    arrival: float
    service: int
    bucket: int | None = None
    engine: int | None = None
    admitted: float | None = None
    prefill_start: float | None = None
    first: float | None = None
    finish: float | None = None
    reused: int = 0
    generated: int = 0


class Engine:
    def __init__(self, cfg):
        self.prefills = deque()
        self.decoders = []
        self.tokens = self.prefill_tokens = 0
        self.busy = False
        self.busy_in_window = 0.0
        self.service_meter = self.reports = None
        self.pd_capacity = None

    @property
    def running(self):
        return len(self.prefills) + len(self.decoders)

    def admit(self, job, index, now):
        job.engine, job.admitted = index, now
        self.prefills.append(job)
        self.tokens += job.req.input_tokens
        self.prefill_tokens += job.req.input_tokens
        if self.service_meter:
            self.service_meter.change(now, job, 1)
        if self.reports:
            self.reports.record(now, self)

    def complete(self, now, steps):
        self.busy = False
        if steps == 0:
            job = self.prefills.popleft()
            if not self.prefills and self.pd_capacity is not None:
                self.pd_capacity.empty(now)
            if self.service_meter:
                self.service_meter.change(now, job, -1)
            self.prefill_tokens -= job.req.input_tokens
            self.cache.publish(job.req)
            job.first, job.generated = now, 1
            # The admission ledger counts all emitted tokens. The KV context
            # for the next decode step still excludes the most recent token.
            self.tokens += 1
            self.decoders.append(job)
        else:
            self.tokens += len(self.decoders) * steps
            for job in self.decoders:
                job.generated += steps
        survivors = []
        for job in self.decoders:
            if job.generated == job.req.output_tokens:
                job.finish = now
                self.tokens -= job.req.input_tokens + job.generated
            else:
                survivors.append(job)
        self.decoders = survivors
        if self.reports:
            self.reports.record(now, self)


def uniform(seed, req, stage):
    # Paired randomness is independent of kernel order, queueing and policy.
    data = f"{seed}:{req.request_id}:{stage}".encode()
    return (int.from_bytes(hashlib.sha256(data).digest()[:8], "big") >> 11) / 2**53


class Service:
    engine_class = Engine

    def __init__(self, cfg, batching, seed):
        self.cfg, self.batching, self.seed = cfg, batching, seed
        self.engines = [self.engine_class(cfg) for _ in range(cfg.engines_per_service)]
        self.state = {}
        if batching == engine_policy.PD and cfg.policy.revised and cfg.policy.pd_budget:
            pd = PDPlacement(len(self.engines), cfg.policy, cfg.request_limit, cfg.token_limit)
            self.state["pd"] = pd
            for engine, capacity in zip(self.engines, pd.capacities):
                engine.pd_capacity = capacity
        self.bucketed = batching in engine_policy.BUCKETED
        self.queues = [deque() for _ in self.engines] if self.bucketed else [deque()]

    def enqueue(self, job, loads, observations):
        if self.bucketed:
            u = uniform(self.seed, job.req, "bucket")
            job.bucket = choose_bucket(self.batching, job.req, loads, self.cfg.policy, u, self.state,
                                       now=job.arrival)
            observations.selected(job, loads)
        self.queues[job.bucket or 0].append(job)

    def drain(self, now):
        admission.drain(self, now, uniform)


class Replay:
    service_class = Service

    def __init__(self, cfg, traffic, batching, seed, *, model):
        if traffic not in service_policy.LABELS or batching not in engine_policy.LABELS:
            raise ValueError(f"unknown policy pair: {traffic} / {batching}")
        self.cfg, self.traffic, self.batching, self.seed = cfg, traffic, batching, seed
        self.services = [self.service_class(cfg, batching, seed) for _ in cfg.policy.weights]
        self.route_state = {"bucketed": self.services[0].bucketed}
        self.model = model

    def run(self, requests, start_ms, end_ms, warmup_ms=0, *, single_step=False, rate=1.0):
        """Scale the arrival clock and observation window together, never service times.

        Input boundaries are in original trace time. Job times are relative to
        the start of the simulated window, in milliseconds.
        """
        if not math.isfinite(rate) or rate <= 0:
            raise ValueError("arrival rate multiplier must be finite and positive")
        if not 0 <= warmup_ms < end_ms - start_ms or not requests:
            raise ValueError("empty workload or invalid measurement interval")
        duration = (end_ms - start_ms) / rate
        warmup_ms = warmup_ms / rate
        if any(r.arrival_ms < start_ms or r.arrival_ms >= end_ms or
               (i and r.arrival_ms < requests[i-1].arrival_ms) for i, r in enumerate(requests)):
            raise ValueError("requests must be ordered and inside the replay window")
        if self.model.counters["prefill_calls"]:
            raise ValueError("use a fresh replay for each seed and policy")
        engines = [e for service in self.services for e in service.engines]
        observations = Observations(self, warmup_ms)
        self.diagnostics = observations.diagnostics
        events, jobs = [], []
        cursor = 0

        def arrival():
            return (requests[cursor].arrival_ms - start_ms) / rate if cursor < len(requests) else math.inf

        wakeup = math.inf
        observe = getattr(self.model, "observe_launch", None)
        while cursor < len(requests) or events or wakeup < math.inf:
            now = min(arrival(), events[0][0] if events else math.inf, wakeup)
            # Complete all kernels first. Queue heads already waiting get priority.
            while events and events[0][0] == now:
                _, index, steps = heapq.heappop(events)
                if self.traffic == "cache_aware_balanced" and not observations.meter and not steps:
                    engine = engines[index]
                    completed = getattr(engine, "finishing_prefills", None)
                    if completed is None:
                        completed = (engine.prefills[0],) if getattr(engine, "prefill_final", True) else ()
                    for job in completed:
                        observe_prefill(self.route_state, now, job)
                engines[index].complete(now, steps)
            for service in self.services:
                service.drain(now)
            while arrival() == now:
                req = requests[cursor]
                cursor += 1
                u = uniform(self.seed, req, "service")
                sid, loads = observations.route(req, now, u)
                job = Job(req, now, sid)
                jobs.append(job)
                self.services[sid].enqueue(job, loads, observations)
                self.services[sid].drain(now)
            # No further routing decisions after the final arrival. Avoid
            # retaining a long tail of decode reports while queues drain.
            if cursor == len(requests) and observations.meter:
                for engine in engines:
                    engine.service_meter = engine.reports = None
                observations.meter = None
            if self.batching == engine_policy.BATCH:
                wakeup = min(admission.next_wakeup(s, now) for s in self.services)
                if wakeup <= now:
                    raise RuntimeError("batch timer did not advance")
            elif self.batching == engine_policy.TPS and hasattr(self.services[0], "next_wakeup"):
                wakeup = min(s.next_wakeup(now) for s in self.services)
                if wakeup <= now:
                    raise RuntimeError("TPS timer did not advance")
            for i, engine in enumerate(engines):
                if engine.busy or not engine.running:
                    continue
                steps, cost = engine.launch(now, self.model, min(arrival(), wakeup) - now, single_step)
                if observe is not None:
                    observe(engine, now, steps, cost, warmup_ms, duration)
                engine.busy_in_window += max(0, min(now + cost, duration) - max(now, warmup_ms))
                heapq.heappush(events, (now + cost, i, steps))

        if (len(jobs) != len(requests) or any(j.finish is None for j in jobs)
                or any(e.running or e.tokens or e.prefill_tokens for e in engines)):
            raise RuntimeError("unfinished requests or inconsistent engine counters after drain")
        self.busy_pct = (100 * sum(e.busy_in_window for e in engines)
                         / (len(engines) * (duration - warmup_ms)))
        return jobs

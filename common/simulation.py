"""Open-loop arrivals, service queues and non-preemptible per-engine kernels."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
import heapq
import math

from typing import TYPE_CHECKING

from .constants import CACHE_TOKENS
from .policies import Load, PolicyConfig, choose_bucket, choose_service

if TYPE_CHECKING:
    from .frontier_cache import PageRequest


TRAFFIC = ("weighted", "cache_aware", "length_aware")
BATCHING = ("fixed-continuous-batching", "dynamic-continuous-batching",
            "cache-aware-batching", "length-aware-batching")
REFERENCE = (TRAFFIC[0], BATCHING[0])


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

    def __post_init__(self):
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

    @property
    def running(self):
        return len(self.prefills) + len(self.decoders)

    def available(self, cfg, fixed):
        return (self.running < cfg.request_limit and len(self.prefills) < cfg.policy.prefill_limit
                and (fixed or (self.tokens < cfg.token_limit
                               and self.prefill_tokens < cfg.policy.prefill_token_limit)))

    def admit(self, job, index, now):
        job.engine, job.admitted = index, now
        self.prefills.append(job)
        self.tokens += job.req.input_tokens
        self.prefill_tokens += job.req.input_tokens

    def complete(self, now, steps):
        self.busy = False
        if steps == 0:
            job = self.prefills.popleft()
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
        self.extra = None
        if batching not in BATCHING:
            from . import engine_ext
            self.extra = engine_ext
        self.bucketed = self.extra.is_bucketed(batching) if self.extra else batching in BATCHING[2:]
        self.queues = [deque() for _ in self.engines] if self.bucketed else [deque()]

    def snapshot(self, req):
        return [Load(e.running, e.tokens, len(e.prefills), e.prefill_tokens,
                     len(self.queues[i if self.bucketed else 0]), e.cache.peek(req) / req.input_tokens)
                for i, e in enumerate(self.engines)]

    def enqueue(self, job, loads):
        if self.bucketed:
            u = uniform(self.seed, job.req, "bucket")
            if self.extra:
                job.bucket = self.extra.choose(self.batching, job.req, loads, self.cfg.policy, u, self.state)
            else:
                job.bucket = choose_bucket(self.batching, job.req.input_tokens, loads, self.cfg.policy, u)
        self.queues[job.bucket or 0].append(job)

    def drain(self, now):
        if self.extra:
            return self.extra.drain(self, now, uniform)
        if not self.bucketed:
            queue = self.queues[0]
            while queue:
                ids = [i for i, e in enumerate(self.engines)
                       if e.available(self.cfg, self.batching == BATCHING[0])]
                if not ids:
                    break
                least = min(self.engines[i].running for i in ids)
                ties = [i for i in ids if self.engines[i].running == least]
                job = queue.popleft()
                i = ties[int(uniform(self.seed, job.req, "tie") * len(ties))]
                self.engines[i].admit(job, i, now)
            return

        # One primary bucket per engine, all other buckets in the steal range.
        # Drain owners first. Only queued work can move, never a running job.
        for i, (engine, queue) in enumerate(zip(self.engines, self.queues)):
            while queue and engine.available(self.cfg, False):
                engine.admit(queue.popleft(), i, now)
        waiting = sum(map(len, self.queues))
        for i, engine in enumerate(self.engines):
            while waiting > self.cfg.steal_after and engine.available(self.cfg, False):
                source = next(q for q in self.queues if q)
                engine.admit(source.popleft(), i, now)
                waiting -= 1


class Replay:
    service_class = Service

    def __init__(self, cfg, traffic, batching, seed, *, model):
        self.route_ext = None
        if traffic not in TRAFFIC:
            from . import traffic_ext
            if traffic not in traffic_ext.TRAFFIC_EXTRA:
                raise ValueError("unknown traffic policy")
            self.route_ext = traffic_ext
        if batching not in BATCHING:
            from .engine_ext import BATCHING_EXTRA
            if batching not in BATCHING_EXTRA:
                raise ValueError("unknown batching policy")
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
                if (self.traffic == "cache_aware_balanced" and not steps
                        and getattr(engines[index], "prefill_final", True)):
                    self.route_ext.observe_prefill(self.route_state, now, engines[index].prefills[0])
                engines[index].complete(now, steps)
            for service in self.services:
                service.drain(now)
            while arrival() == now:
                req = requests[cursor]
                cursor += 1
                states = [s.snapshot(req) for s in self.services]
                u = uniform(self.seed, req, "service")
                if self.route_ext:
                    self.route_state["now_ms"] = now
                    sid = self.route_ext.choose(self.traffic, req, states, self.cfg.policy, u, self.route_state)
                else:
                    sid = choose_service(self.traffic, req.input_tokens, states, self.cfg.policy, u)
                job = Job(req, now, sid)
                jobs.append(job)
                self.services[sid].enqueue(job, states[sid])
                self.services[sid].drain(now)
            if self.batching == "batch-level":
                wakeup = min(s.extra.next_wakeup(s, now) for s in self.services)
                if wakeup <= now:
                    raise RuntimeError("batch timer did not advance")
            elif self.batching == "tps-batching" and hasattr(self.services[0], "next_wakeup"):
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

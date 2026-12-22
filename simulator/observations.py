"""Routing observations for W1. These snapshots never control physical KV or admission."""
from __future__ import annotations

from collections import deque
import math

from .constants import PAGE
from .policies import engine
from .policies.base import Load
from .policies.service.routing import choose_service, observe_uncached


class PrefixTable:
    """A virtual-service or deployment index of prior routes, independent of page lifetime."""

    def __init__(self, count, ttl_ms, *, service):
        self.count = count
        self.ttl = ttl_ms
        self.service = service
        self.entries = {}

    def keys(self, req):
        # W1 page IDs already encode the whole path from the root.
        position = 256 if self.service else 64
        while position <= req.input_tokens:
            yield position, req.pages[position // PAGE - 1]
            middle = position + position // 2
            if self.service and middle <= req.input_tokens:
                yield middle, req.pages[middle // PAGE - 1]
            position *= 2

    def lookup(self, req, now):
        hits = [0.] * self.count
        for key in self.keys(req):
            entry = self.entries.get(key)
            if entry is None:
                continue
            expires, members = entry
            if expires <= now:
                del self.entries[key]
                continue
            self.entries[key] = (now + self.ttl, members)
            ratio = key[0] / req.input_tokens
            for i in members:
                hits[i] = ratio  # ascending probe lengths
        return hits

    def publish(self, req, now, member):
        for key in self.keys(req):
            entry = self.entries.get(key)
            members = entry[1] if entry and entry[0] > now else set()
            members.add(member)
            self.entries[key] = (now + self.ttl, members)


class ServiceMeter:
    """Consume prefill changes through the last visible sample, without adding kernel events."""

    def __init__(self, services, period, delay, balanced):
        self.period = period
        self.delay = delay
        self.balanced = balanced
        self.prefills = [[0] * len(s.engines) for s in services]
        self.pending = deque()
        self.arrival_time = None

    def change(self, now, job, delta):
        # At a sampling boundary, completions and pulls by already queued work
        # precede the sample. Admissions caused by new arrivals follow it.
        after_sample = self.period > 0 and self.arrival_time == now
        uncached = job.req.input_tokens - job.reused if self.balanced and delta < 0 else None
        self.pending.append((now, after_sample, job.service, job.engine, delta, uncached))

    def read(self, now, state):
        self.arrival_time = now
        cutoff = now - self.delay
        if self.period:
            cutoff = math.floor(cutoff / self.period) * self.period
        while self.pending:
            at, after_sample, sid, i, delta, uncached = self.pending[0]
            if at > cutoff or (at == cutoff and after_sample):
                break
            self.pending.popleft()
            self.prefills[sid][i] += delta
            if uncached is not None:
                observe_uncached(state, at, sid, uncached)
        state["now_ms"] = cutoff
        return self.prefills


class EngineReports:
    """Per-engine state changes become visible after the configured transport delay."""

    def __init__(self):
        self.pending = deque()
        self.latest = (0, 0, 0, 0)

    def record(self, now, worker):
        self.pending.append((now, (worker.running, worker.tokens, len(worker.prefills),
                                   worker.prefill_tokens)))

    def read(self, cutoff):
        while self.pending and self.pending[0][0] <= cutoff:
            self.latest = self.pending.popleft()[1]
        return self.latest


class Observations:
    def __init__(self, replay, warmup_ms):
        self.cfg = cfg = replay.cfg.policy
        self.services = replay.services
        self.traffic = replay.traffic
        self.state = replay.route_state
        self.warmup = warmup_ms
        self.service_cache = self.traffic in (
            "cache_aware", "length_aware", "cache_aware_pure", "cache_aware_balanced")
        self.engine_cache = replay.batching in (engine.CACHE, engine.MULTI)
        self.service_index = self.engine_indices = self.meter = None
        if cfg.estimated and self.service_cache:
            self.service_index = PrefixTable(len(self.services), cfg.prefix_ttl_ms, service=True)
        if cfg.estimated and self.engine_cache:
            self.engine_indices = [PrefixTable(len(s.engines), cfg.prefix_ttl_ms, service=False)
                                   for s in self.services]
        if cfg.reported and (cfg.report_ms or cfg.report_delay_ms):
            self.meter = ServiceMeter(self.services, cfg.report_ms, cfg.report_delay_ms,
                                      self.traffic == "cache_aware_balanced")
            for s in self.services:
                for e in s.engines:
                    e.service_meter = self.meter
                    if cfg.report_delay_ms and s.bucketed:
                        e.reports = EngineReports()
        self.diagnostics = dict(service_n=0, service_hit_ae=0., service_predicted=0, service_false=0,
                                engine_n=0, engine_hit_ae=0., engine_predicted=0, engine_false=0,
                                load_n=0, load_ae=0.)

    def _compare(self, layer, predicted, actual):
        d = self.diagnostics
        d[layer + "_n"] += 1
        d[layer + "_hit_ae"] += abs(predicted - actual)
        d[layer + "_predicted"] += int(predicted > 0)
        d[layer + "_false"] += int(predicted > 0 and actual == 0)

    def route(self, req, now, u):
        self.state["now_ms"] = now
        sampled = self.meter.read(now, self.state) if self.meter else None
        estimates = self.service_index.lookup(req, now) if self.service_index else None
        states = []
        for sid, s in enumerate(self.services):
            group = []
            for i, e in enumerate(s.engines):
                hit = 0.
                if estimates is not None:
                    hit = estimates[sid]
                elif self.service_cache:
                    hit = e.cache.peek(req) / req.input_tokens
                prefill = sampled[sid][i] if sampled is not None else len(e.prefills)
                group.append(Load(e.running, e.tokens, prefill, e.prefill_tokens,
                                  len(s.queues[i if s.bucketed else 0]), hit))
            states.append(group)
        sid = choose_service(self.traffic, req, states, self.cfg, u, self.state)
        s = self.services[sid]
        group = states[sid]
        if self.service_index:
            self.service_index.publish(req, now, sid)
        if now >= self.warmup:
            self.diagnostics["load_n"] += 1
            if sampled is not None:
                actual = sum(len(e.prefills) for e in s.engines)
                self.diagnostics["load_ae"] += (abs(sum(sampled[sid]) - actual)
                                                 / (len(group) * self.cfg.prefill_limit))
            if self.service_cache:
                predicted = max(e.hit for e in group)
                actual = (max(e.cache.peek(req) for e in s.engines) / req.input_tokens
                          if self.service_index else predicted)
                self._compare("service", predicted, actual)
        if not s.bucketed:
            return sid, group

        # Deployment-level routing uses a separate index and sees individual
        # load updates without the periodic service-side sampling.
        hits = self.engine_indices[sid].lookup(req, now) if self.engine_indices else None
        loads = []
        for i, e in enumerate(s.engines):
            hit = 0.
            if hits is not None:
                hit = hits[i]
            elif self.engine_cache:
                hit = group[i].hit if self.service_cache else e.cache.peek(req) / req.input_tokens
            fields = (e.reports.read(now - self.cfg.report_delay_ms) if e.reports else
                      (e.running, e.tokens, len(e.prefills), e.prefill_tokens))
            loads.append(Load(*fields, group[i].queued, hit))
        return sid, loads

    def selected(self, job, loads):
        if not self.engine_cache:
            return
        sid, i, now, req = job.service, job.bucket, job.arrival, job.req
        if self.engine_indices:
            self.engine_indices[sid].publish(req, now, i)
        if now >= self.warmup:
            predicted = loads[i].hit
            actual = (self.services[sid].engines[i].cache.peek(req) / req.input_tokens
                      if self.engine_indices else predicted)
            self._compare("engine", predicted, actual)

"""W2 prefill-only E3 routing, driven by real TP8 worker completions.

Admission and request queues are shared with W1. The W2 kernel has coarser
prefix observations and a different assignment of service length preferences.
Neither affects the physical vLLM block size or its reported reuse count.
"""
from __future__ import annotations

import math

from live_policy import Router as LiveRouter, _ServicePrefixes
from simulator.constants import PAGE, PREFILL_BLOCK
from simulator.observations import Observations
from simulator.policies import engine
from simulator.policies.base import Load, draw
from simulator.policies.service.routing import affinity


class _Prefixes(_ServicePrefixes):
    def keys(self, req):
        # W2 PrefixIndex in simulator/prefill/observations.h only knows
        # complete 256-token blocks. In particular it never probes 384.
        depth = PREFILL_BLOCK
        while depth <= req.input_tokens:
            yield depth, req.pages[depth // PAGE - 1]
            middle = depth + depth // 2
            if self.service and depth >= 2 * PREFILL_BLOCK and middle <= req.input_tokens:
                yield middle, req.pages[middle // PAGE - 1]
            depth *= 2


class _Observations(Observations):
    def __init__(self, replay, warmup_ms):
        super().__init__(replay, warmup_ms)
        split = self.cfg.length_split
        self.service_length = (split / 2, split, 2 * split)
        ttl = self.cfg.prefix_ttl_ms
        if self.service_index is not None:
            self.service_index = _Prefixes(len(self.services), ttl, service=True)
        if self.engine_indices is not None:
            self.engine_indices = [_Prefixes(len(s.engines), ttl, service=False)
                                   for s in self.services]

    def route(self, req, now, u):
        if self.traffic != "length_aware":
            return super().route(req, now, u)
        # Match w2.run.length_roles and ServiceSelector::choose. Only
        # service 0 prefers short requests. The five long services share
        # one range. The best hit includes all services before filtering.
        sample = self.meter.read(now, self.state)
        hits = self.service_index.lookup(req, now)
        cfg = self.cfg
        n = req.input_tokens
        long_min, split, short_max = self.service_length
        best = max(hits)
        scores = {}
        for i, counts in enumerate(sample):
            load = sum(counts) / (len(counts) * cfg.prefill_limit)
            if i == 0:
                accept, prefer = (0, short_max), (1, split)
            else:
                accept, prefer = (long_min, math.inf), (split, math.inf)
            if not accept[0] <= n <= accept[1] or load > .6 and not prefer[0] <= n <= prefer[1]:
                continue
            scores[i] = (math.log2(cfg.weights[i]) + cfg.prefill_bs_weight * (1 - load)
                         + cfg.cache_hit_weight * hits[i]
                         + cfg.length_affinity_weight * affinity(n, accept, prefer, best))
        sid = draw(scores, u, len(scores), 2.)
        self.service_index.publish(req, now, sid)
        service = self.services[sid]
        if now >= self.warmup:
            d = self.diagnostics
            d["load_n"] += 1
            actual = sum(len(e.prefills) for e in service.engines)
            d["load_ae"] += abs(sum(sample[sid]) - actual) / (len(service.engines) * cfg.prefill_limit)
            self._compare("service", hits[sid],
                          max(e.cache.peek(req) for e in service.engines) / n)
        # Once the service is chosen, E3 request selection uses live admission
        # counters, not the service's one-second sampled report.
        predictions = self.engine_indices[sid].lookup(req, now) if self.engine_indices else None
        loads = []
        for i, worker in enumerate(service.engines):
            queued = len(service.queues[i if service.bucketed else 0])
            loads.append(Load(worker.running, worker.tokens, len(worker.prefills),
                              worker.prefill_tokens, queued, predictions[i] if predictions else 0.))
        return sid, loads


class Router(LiveRouter):
    """Limit live W2 to the six-by-six comparison and frozen E3 topology."""

    def _observations(self, warmup_ms):
        cfg, p = self.cfg, self.cfg.policy
        if (len(p.weights) != 6 or cfg.engines_per_service != 2 or not p.revised
                or not p.estimated or not p.reported or p.report_ms != 1000
                or p.report_delay_ms != 0 or p.length_split != 24576
                or p.length_affinity_weight != 5 or PREFILL_BLOCK != 256 or PAGE != 16):
            raise ValueError("Expected W2 6 × 2 E3 routing and 256-token prefix blocks")
        if (self.traffic in ("user_weighted", "session_affinity_hrw")
                or self.batching not in (engine.FIXED, engine.DYNAMIC, engine.CACHE,
                                         engine.LENGTH, engine.ISOLATED, engine.BATCH)):
            raise ValueError("Not a comparable W2 pair")
        return _Observations(self, warmup_ms)

    def arrive(self, req, now_ms):
        if req.output_tokens != 1:
            raise ValueError("W2 requires exactly one output token per request")
        return super().arrive(req, now_ms)


class Length263648Router(Router):
    """Opt in to W2's 26K/36K/48K service ranges without changing engine selection."""

    def _observations(self, warmup_ms):
        obs = super()._observations(warmup_ms)
        obs.service_length = (26 * 1024, 36 * 1024, 48 * 1024)
        return obs

"""Admission control using recent decode throughput and a service reference rate."""
from __future__ import annotations

import math

from . import TPS
from .admission import available
from ...frontier_cache import CacheEngine, CacheReplay, CacheService
from ...simulation import uniform


MINUTE_MS = 60_000
FIRST_POLL_MS = 1_000
NODE_POLL_MS = 100
SERVICE_POLL_MS = 10_000
BACKOFF_MS = 200
RATIO = 0.85


class TPSEngine(CacheEngine):
    def __init__(self, cfg, history=None):
        super().__init__(cfg)
        self.history = {} if history is None else history
        self.minute_offset = 0
        self.retry_at = None
        self.last_emit = None
        self.span_start = self.steps = self.step_ms = 0
        self.sample_at = -1
        self.sample_tps = None

    def launch(self, now, model, horizon, single_step):
        steps, cost = super().launch(now, model, horizon, single_step)
        # FrontierTime compresses equal-cost steps of an unchanged decode batch.
        self.span_start, self.steps = now, steps
        self.step_ms = cost / steps if steps else 0
        return steps, cost

    def node_tps(self, now):
        """Read the latest 100 ms sample. No sampling events during long tails."""
        if now < FIRST_POLL_MS:
            return None
        tick = int(now) // NODE_POLL_MS * NODE_POLL_MS
        if tick == self.sample_at:
            return self.sample_tps
        self.sample_at = tick
        self.sample_tps = None
        if self.decoders:
            # Include only tokens already emitted by the sampled clock tick.
            extra = 0
            if self.steps and tick > self.span_start:
                extra = min(self.steps, int((tick - self.span_start) / self.step_ms))
            emit = self.span_start + extra * self.step_ms if extra else self.last_emit
            # New decoders have TPS zero until their second response. Every
            # other active decoder participated in the last decode iteration.
            self.sample_tps = sum(
                (j.generated + extra) * 1000 / (emit - j.first)
                for j in self.decoders if j.generated + extra > 1
            ) / len(self.decoders)
        return self.sample_tps

    def complete(self, now, steps):
        # Preserve the last polling tick before changing the in-flight set.
        # At exact ties, the simulator processes completions before sampling.
        if now % NODE_POLL_MS:
            self.node_tps(now)
        before = self.decoders if steps else (*self.decoders, self.prefills[0])
        emitted_decode = bool(self.decoders)
        super().complete(now, steps)
        if emitted_decode:
            self.last_emit = now
        self.steps = 0
        for job in before:
            if job.finish is not None:
                key = int(now + self.minute_offset) // MINUTE_MS
                bucket = self.history.setdefault(key, [0, 0.0])
                bucket[0] += job.generated
                bucket[1] += now - job.first


class TPSService(CacheService):
    def __init__(self, cfg, batching, seed):
        if batching != TPS:
            raise ValueError("TPSService requires tps-batching")
        super().__init__(cfg, batching, seed)
        self.history = {}
        self.engines = [TPSEngine(cfg, self.history) for _ in self.engines]
        self.state["backoffs"] = 0

    def reference_tps(self, now):
        """Last completed service minute, refreshed every 10 s after startup."""
        if now < FIRST_POLL_MS:
            return None
        poll = FIRST_POLL_MS + (int(now)-FIRST_POLL_MS)//SERVICE_POLL_MS * SERVICE_POLL_MS
        minute = (poll + self.engines[0].minute_offset) // MINUTE_MS - 1
        count, duration = self.history.get(minute, (0, 0.0))
        return count * 1000 / duration if duration > 0 else None

    def drain(self, now):
        queue = self.queues[0]
        if not queue:
            return
        reference = self.reference_tps(now)
        while queue:
            ids = []
            for i, e in enumerate(self.engines):
                if e.retry_at is not None and now < e.retry_at:
                    continue
                if not available(e, self.cfg):
                    continue
                # Back off before admission. On wakeup, an engine
                # can admit one request even at a low observed rate.
                if e.retry_at != now and reference is not None:
                    node = e.node_tps(now)
                    if node is not None and node < RATIO * reference:
                        e.retry_at = now + BACKOFF_MS
                        self.state["backoffs"] += 1
                        continue
                ids.append(i)
            if not ids:
                return
            least = min(self.engines[i].running for i in ids)
            ties = [i for i in ids if self.engines[i].running == least]
            i = ties[int(uniform(self.seed, queue[0].req, "tie") * len(ties))]
            self.engines[i].retry_at = None
            self.engines[i].admit(queue.popleft(), i, now)

    def next_wakeup(self, now):
        if not self.queues[0]:
            return math.inf
        return min((e.retry_at for e in self.engines
                    if e.retry_at is not None and e.retry_at > now), default=math.inf)


class TPSReplay(CacheReplay):
    service_class = TPSService

    def run(self, requests, start_ms, end_ms, warmup_ms=0, *, single_step=False, rate=1.0):
        for service in self.services:
            for engine in service.engines:
                engine.minute_offset = start_ms % MINUTE_MS
        return super().run(requests, start_ms, end_ms, warmup_ms, single_step=single_step, rate=rate)

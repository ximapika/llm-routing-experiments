"""W1 cache-aware placement using Frontier H200 TP8 times and one local KV pool."""
from __future__ import annotations

from array import array
from collections import OrderedDict
from dataclasses import dataclass

from .simulation import Engine, Replay, Service

from .constants import CHUNK, PAGE, TP


@dataclass(frozen=True)
class PageRequest:
    request_id: str
    arrival_ms: int | float
    input_tokens: int
    output_tokens: int
    pages: array
    user_location: float | None = None
    affinity_bucket: int | None = None
    sticky_bucket: int | None = None


class PagePool:
    """Pinned live pages and inactive LRU pages share one physical budget.

    Reserve the missing prompt pages at prefill launch. Newly computed pages
    become visible at first token. Output and partial pages are private.
    """
    def __init__(self, tokens):
        self.capacity = tokens // PAGE
        self.refs = {}
        self.idle = OrderedDict()
        self.private = self.reserved = self.peak = self.evictions = 0

    def peek(self, req):
        # Frontier leaves at least one input token for the logits.
        cap = (req.input_tokens - 1) // PAGE
        for i, key in enumerate(req.pages):
            if i == cap or key not in self.refs:
                return i * PAGE
        return len(req.pages) * PAGE

    def trim(self):
        used = len(self.refs) + self.private + self.reserved
        while used > self.capacity:
            if not self.idle:
                raise RuntimeError("live KV exceeds the physical engine budget")
            key, _ = self.idle.popitem(last=False)
            del self.refs[key]
            used -= 1
            self.evictions += 1
        self.peak = max(self.peak, used)

    def reserve(self, req):
        # A full-hit last page can be resident but must still be recomputed.
        # Keep its storage and pin it like any other resident page.
        if self.reserved:
            raise RuntimeError("overlapping prefills on a serial engine")
        for key in req.pages:
            if key not in self.refs:
                self.reserved += 1
            else:
                if self.refs[key] == 0:
                    del self.idle[key]
                self.refs[key] += 1
        self.reserved += int(bool(req.input_tokens % PAGE))
        self.trim()

    def publish(self, req):
        for key in req.pages:
            if key not in self.refs:
                self.refs[key] = 1
        self.reserved = 0

    def release(self, req):
        # Keep ancestors later in LRU order than their suffixes.
        for key in reversed(req.pages):
            self.refs[key] -= 1
            if self.refs[key] == 0:
                self.idle[key] = None


def private_pages(job, steps=0):
    # The last emitted token has not gone through a subsequent forward pass.
    return (job.req.input_tokens % PAGE + job.generated + steps - 1 + PAGE - 1) // PAGE


class CacheEngine(Engine):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.cache = PagePool(cfg.cache_tokens)
        self.last_end = None
        self.prefill_final = False
        self.processed = 0
        self.chunk = None

    def launch(self, now, model, horizon, single_step):
        """A positive steps value denotes a pure decode span. Zero schedules
        one chunk, plus a decode token for each decoder already in flight.
        """
        self.busy = True
        contexts = [j.req.input_tokens + j.generated - 1 for j in self.decoders]
        if not self.prefills:
            limit = 1 if single_step else min(j.req.output_tokens-j.generated for j in self.decoders)
            return model.decode_span(contexts, limit, horizon)
        job = self.prefills[0]
        count = model.counters
        if job.prefill_start is None:
            job.prefill_start = now
            job.reused = self.cache.peek(job.req)
            self.cache.reserve(job.req)
            self.processed = job.reused
            count["prefill_calls"] += 1
            count["cached_prefills"] += int(job.reused > 0)
            count["long_prefills"] += int(job.req.input_tokens > CHUNK)
        b, c = len(contexts), self.processed
        q = min(CHUNK-b, job.req.input_tokens-c)
        self.prefill_final = c+q == job.req.input_tokens
        self.chunk = q, c, b, sum(contexts)
        count["prefill_chunks"] += 1
        count["new_tokens"] += q
        if b:
            if hasattr(model, "predict_step"):
                cost, self.mixed_device_ms = model.predict_step(q, c, contexts)
            else:
                cost, self.mixed_device_ms = model.mixed_ms(*self.chunk)
            count["mixed_steps"] += 1
            count["decode_steps"] += 1
            count["decode_tokens"] += b
            count["max_batch"] = max(count["max_batch"], b)
        else:
            idle = self.last_end is None or now - self.last_end >= 500
            cost = model.chunk_ms(q, c, idle)
        return 0, cost

    def complete(self, now, steps):
        # The in-flight set cannot change during a launch. Finish its decode
        # tokens before adding the new request, so it never gets a second
        # token at the same timestamp as its first.
        advances = steps or int(bool(self.decoders))
        if advances:
            self.cache.private = sum(private_pages(j, advances) for j in self.decoders)
            self.cache.trim()
            previous = self.decoders
            super().complete(now, advances)
            for j in previous:
                if j.finish is not None:
                    self.cache.release(j.req)
        if not steps:
            self.processed += self.chunk[0]
            if self.prefill_final:
                job = self.prefills[0]
                super().complete(now, 0)
                if job.finish is not None:
                    self.cache.release(job.req)
                self.processed = 0
            self.busy = False
            self.chunk = None
        self.cache.private = sum(private_pages(j) for j in self.decoders)
        self.cache.trim()
        self.last_end = now


class CacheService(Service):
    engine_class = CacheEngine

    def drain(self, now):
        if any(self.queues):
            super().drain(now)


class CacheReplay(Replay):
    service_class = CacheService

"""W1 cache-aware placement with Frontier TP8 times and one local KV pool."""
from __future__ import annotations

from array import array
from collections import OrderedDict, deque
from dataclasses import dataclass
from itertools import islice

from .simulation import Engine, Replay, Service
from .frontier.native import NativeClock

from .constants import CHUNK, PAGE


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

    Reserve the missing prompt pages at prefill launch. A later prompt in
    the same pass can use its predecessors' full pages. External cache
    observations see them only at first token. Partial pages stay private.
    """
    def __init__(self, tokens):
        self.capacity = tokens // PAGE
        self.refs = {}
        self.idle = OrderedDict()
        self._pending = {}
        self._reservations = deque()
        self.private = self.reserved = self.peak = self.evictions = 0

    def peek(self, req, *, scheduled=False):
        # Frontier leaves at least one input token for the logits.
        cap = (req.input_tokens - 1) // PAGE
        for i, key in enumerate(req.pages):
            if i == cap or (key not in self.refs and not (scheduled and key in self._pending)):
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

    def pinned_in(self, req):
        return sum(bool(self.refs.get(k) or k in self._pending) for k in req.pages)

    def reserve(self, req):
        # A full-hit last page can be resident but must still be recomputed.
        # Keep its storage and pin it like any other resident page.
        # Pin a shared pending page for each user but charge it only once.
        missing = int(bool(req.input_tokens % PAGE))
        for key in req.pages:
            if key not in self.refs:
                missing += int(key not in self._pending)
                self._pending[key] = self._pending.get(key, 0) + 1
            else:
                if self.refs[key] == 0:
                    del self.idle[key]
                self.refs[key] += 1
        self._reservations.append((req, missing))
        self.reserved += missing
        self.trim()

    def publish(self, req):
        if not self._reservations or self._reservations[0][0] is not req:
            raise RuntimeError("prefills must publish in reservation order")
        for key in req.pages:
            if key not in self.refs:
                self.refs[key] = self._pending.pop(key)
        self.reserved -= self._reservations.popleft()[1]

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
        self.multi_prefill = cfg.multi_prefill
        self.max_sequences = min(cfg.request_limit, 32)
        self.last_end = None
        self.prefill_final = False
        self.processed = 0
        self.chunk = None
        self.prefill_parts = ()
        self.finishing_prefills = ()

    def _can_reserve(self, req):
        """Allow eviction of idle pages, never of another job in the same pass."""
        pool = self.cache
        known = len(pool.refs) - len(pool.idle) + pool.reserved
        requested = (req.input_tokens + PAGE - 1) // PAGE
        # Each decoder can grow by at most one page this step.
        if known + pool.private + len(self.decoders) + requested <= pool.capacity:
            return True
        private = sum(private_pages(job, 1) for job in self.decoders)
        return known + private + requested - pool.pinned_in(req) <= pool.capacity

    def launch(self, now, model, horizon, single_step):
        """A positive steps value denotes a pure decode span. Zero schedules
        a prefill pass, plus a decode token for each decoder already in flight.
        New arrivals during this pass cannot join it.
        """
        self.busy = True
        contexts = [j.req.input_tokens + j.generated - 1 for j in self.decoders]
        b = len(contexts)
        slots = self.max_sequences - b if self.multi_prefill else 1
        if not self.prefills or slots <= 0:
            limit = 1 if single_step else min(j.req.output_tokens-j.generated for j in self.decoders)
            return model.decode_span(contexts, limit, horizon)
        count = model.counters
        remaining = CHUNK - b
        parts, finishing = [], []
        for job in islice(self.prefills, slots):
            if job.prefill_start is None:
                if self.multi_prefill and not self._can_reserve(job.req):
                    if parts:
                        break
                    if b:
                        return model.decode_span(contexts, 1, horizon)
                    raise RuntimeError("prompt exceeds the physical engine budget")
                job.prefill_start = now
                c = self.cache.peek(job.req)
                if finishing:
                    # A partial consumes all remaining tokens. Hence every
                    # earlier reservation here is complete in this pass,
                    # including a prompt that continued from a prior pass.
                    shared = self.cache.peek(job.req, scheduled=True)
                    count["same_step_reused_tokens"] += shared - c
                    count["same_step_hits"] += int(shared > c)
                    c = shared
                job.reused = c
                self.cache.reserve(job.req)
                count["prefill_calls"] += 1
                count["cached_prefills"] += int(c > 0)
                count["long_prefills"] += int(job.req.input_tokens > CHUNK)
            else:
                # Only the last prompt of the previous pass can be partial.
                c = self.processed
            q = min(remaining, job.req.input_tokens - c)
            final = c + q == job.req.input_tokens
            parts.append((q, c, final))
            if final:
                finishing.append(job)
            remaining -= q
            if not remaining:
                break
        self.prefill_parts = tuple(parts)
        self.finishing_prefills = tuple(finishing)
        # Preserve the original single-prompt view for serial observers.
        q, c, self.prefill_final = parts[0]
        self.chunk = q, c, b, sum(contexts)
        count["prefill_chunks"] += len(parts)
        count["new_tokens"] += CHUNK - b - remaining
        idle = not b and (self.last_end is None or now - self.last_end >= 500)
        if self.multi_prefill:
            count["prefill_steps"] += 1
            count["multi_prefill_steps"] += int(len(parts) > 1)
            count["max_prefill_batch"] = max(count["max_prefill_batch"], len(parts))
            queries = tuple((q, c) for q, c, _ in parts)
            cost, self.mixed_device_ms = model.predict_batch(queries, tuple(contexts), idle)
        elif b:
            if hasattr(model, "predict_step"):
                cost, self.mixed_device_ms = model.predict_step(q, c, contexts)
            else:
                cost, self.mixed_device_ms = model.mixed_ms(*self.chunk)
        else:
            cost = model.chunk_ms(q, c, idle)
        if b:
            count["mixed_steps"] += 1
            count["decode_steps"] += 1
            count["decode_tokens"] += b
            count["max_batch"] = max(count["max_batch"], b)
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
            for job in self.finishing_prefills:
                super().complete(now, 0)
                if job.finish is not None:
                    self.cache.release(job.req)
            q, c, final = self.prefill_parts[-1]
            self.processed = 0 if final else c + q
            self.busy = False
            self.chunk = None
            self.prefill_parts = ()
            self.finishing_prefills = ()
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

    def __init__(self, cfg, traffic, batching, seed, *, model):
        if cfg.multi_prefill:
            if not isinstance(model, NativeClock) or not callable(model.source.predict_batch):
                raise ValueError("multi_prefill requires native Frontier batch timing")
            model.counters.setdefault("same_step_hits", 0)
            model.counters.setdefault("same_step_reused_tokens", 0)
        super().__init__(cfg, traffic, batching, seed, model=model)

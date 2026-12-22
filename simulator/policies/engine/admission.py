"""Shared queues, batch deadlines and work stealing between engine queues."""
from __future__ import annotations

import math

from . import BATCH, DYNAMIC, FIXED, ISOLATED, STICKY
from .selection import _long_count


def available(engine, cfg, fixed=False):
    """Fixed limits concurrent requests. Dynamic also limits the token budgets."""
    return (engine.running < cfg.request_limit and len(engine.prefills) < cfg.policy.prefill_limit
            and (fixed or (engine.tokens < cfg.token_limit
                           and engine.prefill_tokens < cfg.policy.prefill_token_limit)))


def _continuous(service, now, uniform):
    queue = service.queues[0]
    engines = service.engines
    while queue:
        ids = [i for i, e in enumerate(engines) if available(e, service.cfg, service.batching == FIXED)]
        if not ids:
            return
        least = min(engines[i].running for i in ids)
        ties = [i for i in ids if engines[i].running == least]
        job = queue.popleft()
        i = ties[int(uniform(service.seed, job.req, "tie") * len(ties))]
        engines[i].admit(job, i, now)


def next_wakeup(service, now):
    if service.batching == BATCH:
        return service.state.get("deadline", math.inf)
    return math.inf


def _shared(service, now, uniform):
    queue, engines, state = service.queues[0], service.engines, service.state
    while queue:
        # Batch-level and stage both wait until an engine is empty.
        ids = [i for i, e in enumerate(engines) if not e.running]
        if not ids:
            return
        count = 1
        if service.batching == BATCH:
            deadline = state.setdefault("deadline", now + 100.0)
            if len(queue) < 4 and now < deadline:
                return
            state.pop("deadline")
            count = min(len(queue), 4)
            for key, amount in (("batch_count", 1), ("batch_items", count), ("batch_full", int(count == 4))):
                state[key] = state.get(key, 0) + amount
        least = min(engines[i].running for i in ids)
        ties = [i for i in ids if engines[i].running == least]
        i = ties[int(uniform(service.seed, queue[0].req, "tie") * len(ties))]
        for _ in range(count):
            engines[i].admit(queue.popleft(), i, now)


def _source(policy, queues, i, waiting, threshold):
    n = len(queues)
    if policy == ISOLATED:
        long = _long_count(n)
        group = range(long) if i < long else range(long, n)
        return next((queues[j] for j in group if queues[j]), None)
    if policy == STICKY:
        adjacent = queues[(i + 1) % n]
        if len(adjacent) > threshold:
            return adjacent
        threshold = 9
    if waiting > threshold:
        return next(q for q in queues if q)
    return None


def drain(service, now, uniform):
    if service.batching in (FIXED, DYNAMIC):
        return _continuous(service, now, uniform)
    if not service.bucketed:
        return _shared(service, now, uniform)
    queues, engines, cfg = service.queues, service.engines, service.cfg
    for i, (engine, queue) in enumerate(zip(engines, queues)):
        while queue and available(engine, cfg):
            engine.admit(queue.popleft(), i, now)
    waiting = sum(map(len, queues))
    if not waiting:
        return
    for i, engine in enumerate(engines):
        while waiting and available(engine, cfg):
            source = _source(service.batching, queues, i, waiting, cfg.steal_after)
            if source is None:
                break
            engine.admit(source.popleft(), i, now)
            waiting -= 1

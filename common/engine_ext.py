"""Additional queueing and admission policies for a single service."""
from __future__ import annotations

import math
from random import Random

from .policies import choose_bucket


BATCH = "batch-level"
STAGE = "stage-batching"
TPS = "tps-batching"
ISOLATED = "length-isolated-batching"
STICKY = "sticky-session-batching"
MULTI = "multi-stage-batching"
PD = "pd-prefill-batching"
BATCHING_EXTRA = (BATCH, ISOLATED, STICKY, TPS, MULTI, PD, STAGE)


def is_bucketed(policy):
    return policy in (ISOLATED, STICKY, MULTI, PD)


def _owner(bucket, count):
    """Contiguous 1000-way ranges assign the remainder to early owners."""
    width, extra = divmod(1000, count)
    cutoff = extra * (width + 1)
    if bucket < cutoff:
        return bucket // (width + 1)
    return extra + (bucket - cutoff) // width


def _long_count(n):
    return min(n - 1, max(1, int(0.1 * n)))


def _pd(loads, cfg, u):
    # Sample a subset of engines, then rank by load.
    eligible = [i for i, e in enumerate(loads)
                if e.prefilling < cfg.prefill_limit and e.prefill_tokens < cfg.prefill_token_limit]
    if not eligible:
        penalty = [e.running + e.prefilling + e.prefill_tokens for e in loads]
        best = min(penalty)
        eligible = [i for i, x in enumerate(penalty) if x == best]
    size = min(len(eligible), max(3, min(16, math.ceil(len(eligible) * 0.1))))
    if size < len(eligible):
        eligible = Random(u).sample(eligible, size)
    return min(eligible, key=lambda i: (loads[i].prefilling, loads[i].running,
                                        loads[i].prefill_tokens, i))


def choose(policy, req, loads, cfg, u, state):
    if not loads or not is_bucketed(policy):
        raise ValueError("a bucket policy and at least one engine are required")
    if policy == PD:
        return _pd(loads, cfg, u)
    if policy == MULTI:
        return choose_bucket("cache-aware-batching", req.input_tokens, loads, cfg, u)
    bucket = req.sticky_bucket
    if bucket is None:
        bucket = int(u * 1000)
        state["random_bucket"] = state.get("random_bucket", 0) + 1
    n = len(loads)
    if policy == ISOLATED and n > 1:
        long = _long_count(n)
        if req.input_tokens > cfg.length_split:
            return _owner(bucket, long)
        return long + _owner(bucket, n - long)
    return _owner(bucket, n)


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
    if service.batching not in BATCHING_EXTRA:
        raise ValueError("unknown extension scheduler")
    if not is_bucketed(service.batching):
        return _shared(service, now, uniform)
    queues, engines, cfg = service.queues, service.engines, service.cfg
    for i, (engine, queue) in enumerate(zip(engines, queues)):
        while queue and engine.available(cfg, False):
            engine.admit(queue.popleft(), i, now)
    waiting = sum(map(len, queues))
    if not waiting:
        return
    for i, engine in enumerate(engines):
        while waiting and engine.available(cfg, False):
            source = _source(service.batching, queues, i, waiting, cfg.steal_after)
            if source is None:
                break
            engine.admit(source.popleft(), i, now)
            waiting -= 1

"""Shared queues, batch deadlines and work stealing between engine queues."""
from __future__ import annotations

import math

from . import BATCH, DYNAMIC, FIXED, ISOLATED, LENGTH, STICKY
from .selection import _isolated_owner, _long_count


def available(engine, cfg, fixed=False):
    """Fixed limits concurrent requests. Dynamic also limits the token budgets."""
    return (engine.running < cfg.request_limit and len(engine.prefills) < cfg.policy.prefill_limit
            and (fixed or (engine.tokens < cfg.token_limit
                           and engine.prefill_tokens < cfg.policy.prefill_token_limit)))


def take_sorted(service, uniform):
    """Length ZSET, using arrival order to break equal-length ties."""
    queue = service.queues[0]
    remaining = service.cfg.token_limit - min(e.tokens for e in service.engines)
    if remaining > 1:
        candidates = sorted((j.req.input_tokens, i) for i, j in enumerate(queue)
                            if j.req.input_tokens <= remaining)
        if candidates:
            # The source Lua script reduces a random integer in [0,99] modulo N.
            draw = int(uniform(service.seed, queue[0].req, "bucket") * 100)
            _, index = candidates[draw % len(candidates)]
            job = queue[index]
            del queue[index]
            return job
    if not any(e.running for e in service.engines):
        raise ValueError("no sorted request fits the empty engine's token budget")
    return None


def _continuous(service, now, uniform):
    queue = service.queues[0]
    engines = service.engines
    while queue:
        ids = [i for i, e in enumerate(engines) if available(e, service.cfg, service.batching == FIXED)]
        if not ids:
            return
        least = min(engines[i].running for i in ids)
        ties = [i for i in ids if engines[i].running == least]
        if service.batching == DYNAMIC and service.cfg.policy.revised and service.cfg.policy.dynamic_sorted:
            job = take_sorted(service, uniform)
            if job is None:
                return
        else:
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
            # The first batch sets pollWithoutLock=true for subsequent rounds.
            # An unlocked collector stops as soon as the queue is empty.
            if not (service.cfg.policy.revised and state.get("batch_count")):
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


def _source(policy, queues, i, waiting, threshold, cfg, state):
    n = len(queues)
    if policy == ISOLATED:
        long = _long_count(n, state.get("long_share", .1))
        group = range(long) if i < long else range(long, n)
        return next((queues[j] for j in group if queues[j]), None)
    if policy == STICKY:
        adjacent = queues[(i + 1) % n]
        global_after = int(cfg.batch_queue_size * .9) if cfg.revised else 9
        if len(adjacent) > (max(threshold, global_after) if cfg.revised else threshold):
            return adjacent
        threshold = global_after
    if policy == LENGTH and cfg.revised:
        # Dense bucket ids, one engine per logical instance/group.
        start = max(0, i - int(n * cfg.extension_f / 100))
        end = min(n, i + max(2, int(n * cfg.extension_e / 100)) + 1)
        eligible = queues[start:end]
        if sum(map(len, eligible)) > cfg.length_steal_after:
            return next(q for q in eligible if q)
        return None
    if waiting > threshold:
        return next(q for q in queues if q)
    return None


def _reshard_isolated(service, uniform):
    # Only waiting requests move when a worker changes class. Preserve the
    # original sticky or random bucket and never interrupt a running request.
    queues = service.queues
    long = _long_count(len(queues), service.state["long_share"])
    waiting = sorted((j for q in queues for j in q), key=lambda j: j.arrival)
    for q in queues:
        q.clear()
    for j in waiting:
        bucket = j.req.sticky_bucket
        if bucket is None:
            bucket = int(uniform(service.seed, j.req, "bucket") * 1000)
        is_long = j.req.input_tokens > service.cfg.policy.length_split
        queues[_isolated_owner(bucket, len(queues), long, is_long)].append(j)


def drain(service, now, uniform):
    if service.batching in (FIXED, DYNAMIC):
        return _continuous(service, now, uniform)
    if not service.bucketed:
        return _shared(service, now, uniform)
    queues, engines, cfg = service.queues, service.engines, service.cfg
    if service.batching == ISOLATED and service.state.pop("reshard", False):
        _reshard_isolated(service, uniform)
    for i, (engine, queue) in enumerate(zip(engines, queues)):
        while queue and available(engine, cfg):
            engine.admit(queue.popleft(), i, now)
    waiting = sum(map(len, queues))
    if not waiting:
        return
    for i, engine in enumerate(engines):
        while waiting and available(engine, cfg):
            source = _source(service.batching, queues, i, waiting, cfg.steal_after,
                             cfg.policy, service.state)
            if source is None:
                break
            engine.admit(source.popleft(), i, now)
            waiting -= 1

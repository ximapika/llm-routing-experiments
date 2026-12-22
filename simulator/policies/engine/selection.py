"""Select a per-engine queue before admission to the chosen service."""
from __future__ import annotations

import math
from random import Random

from . import BUCKETED, CACHE, ISOLATED, LENGTH, MULTI, PD
from ..base import Load, PolicyConfig, draw


def _cache_bucket(engines: list[Load], cfg: PolicyConfig, u: float) -> int:
    # Filter each capacity in turn, falling back to its minimum if full.
    ids = list(range(len(engines)))
    for field, limit in (("prefilling", cfg.prefill_limit),
                         ("prefill_tokens", cfg.prefill_token_limit)):
        values = {i: getattr(engines[i], field) for i in ids}
        least = min(values.values())
        ids = [i for i in ids if values[i] < limit or values[i] == least]
    # Normalize running requests by 40, omitting the common softmax offset.
    scores = {i: cfg.prefix_match_weight * engines[i].hit
              - cfg.load_weight * engines[i].running / 40 for i in ids}
    k = cfg.top_k_buckets or max(5, math.isqrt(len(engines)))
    return draw(scores, u, k, 2.0)


def _normalize(values: list[float]) -> list[float]:
    low = min(values)
    width = max(max(values) - low, 1e-9)
    return [(value - low) / width for value in values]


def _length_bucket(n: int, engines: list[Load], cfg: PolicyConfig, u: float) -> int:
    # Overlapping length preferences, centered on an exponential grid.
    count = len(engines)
    split = cfg.length_split
    centers = [split * 4 ** (i / count) for i in range(count)]
    aff = _normalize([0.5 - abs(n - center) / (2 * split) for center in centers])
    work = _normalize([e.running + e.queued for e in engines])
    water = _normalize([e.tokens // 10000 for e in engines])
    ids = [i for i, e in enumerate(engines) if e.queued < 2] or range(count)
    scores = {i: aff[i] - work[i] - water[i] for i in ids}
    return draw(scores, u, max(5, math.isqrt(count)), math.e)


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


def choose_bucket(policy, req, loads, cfg, u, state):
    if not loads or policy not in BUCKETED or req.input_tokens < 1:
        raise ValueError("a bucket policy and at least one engine are required")
    if policy == PD:
        return _pd(loads, cfg, u)
    if policy in (CACHE, MULTI):
        return _cache_bucket(loads, cfg, u)
    if policy == LENGTH:
        return _length_bucket(req.input_tokens, loads, cfg, u)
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

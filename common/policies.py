"""Service and queue selectors. Random draws are paired across policies."""
from __future__ import annotations

from dataclasses import dataclass
import math


def scale(n):
    return 1.0 if math.isinf(n) else n / (n + 10000.0)


def affinity(n, accept, prefer, max_hit):
    """Weight length preferences by the best available cache hit."""
    if not accept[0] <= n <= accept[1]:
        return -100.0
    x, a, b, d, z = map(scale, (n, accept[0], prefer[0], prefer[1], accept[1]))
    if x <= b:
        return (x - a) / (b - a)
    if x <= d:
        return 1.0 - (1.0 - max_hit) * (x - b) / (d - b)
    return max_hit * (z - x) / (z - d)


def lottery(weights, uniform):
    """Stable order, equivalent normalized exponential weights; never argmax."""
    if not weights:
        return None
    total = sum(weight for _, weight in weights)
    if total <= 0:
        return None
    threshold = uniform * total
    for key, weight in weights:
        threshold -= weight
        if threshold < 0:
            return key
    return weights[-1][0]


@dataclass(frozen=True)
class PolicyConfig:
    weights: tuple[float, ...] = (1.0, 1.0, 1.0)
    prefill_limit: int = 4
    prefill_token_limit: int = 65536
    length_split: int = 24576
    prefill_bs_weight: float = 20.0
    cache_hit_weight: float = 10.0
    length_affinity_weight: float = 5.0
    prefix_match_weight: float = 20.0
    load_weight: float = 40.0
    top_k_buckets: int | None = None

    def __post_init__(self):
        if len(self.weights) < 2 or any(not math.isfinite(w) or w <= 0 for w in self.weights):
            raise ValueError("W1 requires at least two positive deployment weights")
        if min(self.prefill_limit, self.prefill_token_limit) <= 0 or self.length_split <= 1:
            raise ValueError("positive prefill limits and length_split > 1 required")
        if self.top_k_buckets is not None and self.top_k_buckets < 1:
            raise ValueError("top_k_buckets must be positive")


@dataclass(frozen=True)
class Load:
    running: int
    tokens: int
    prefilling: int
    prefill_tokens: int
    queued: int
    hit: float


def _draw(scores: dict[int, float], u: float, top_k: int, base: float) -> int:
    """Sample exponentiated scores, using engine id for deterministic top-K ties."""
    candidates = sorted(scores, key=scores.get, reverse=True)[:top_k]
    peak = scores[candidates[0]]
    return lottery([(i, base ** (scores[i] - peak)) for i in sorted(candidates)], u)


def choose_service(policy: str, n: int, services: list[list[Load]],
                   cfg: PolicyConfig, u: float) -> int:
    """Choose a homogeneous service by weighted load, prefix and length preferences."""
    if len(services) != len(cfg.weights) or not all(services) or n < 1:
        raise ValueError("expected one weight per nonempty service and a positive input length")
    if policy == "weighted":
        return lottery(list(enumerate(cfg.weights)), u)
    if policy not in ("cache_aware", "length_aware"):
        raise ValueError(f"unknown traffic policy {policy!r}")

    # Estimate the best resident prefix on each deployment, independent of
    # which engine will eventually pull the request.
    hits = [max(e.hit for e in group) for group in services]
    split = cfg.length_split
    # W1 scenario: overlapping accept ranges, full coverage by prefer ranges.
    ranges = (((0, 2 * split), (1, split)), ((split / 2, math.inf), (split, math.inf)))
    scores = {}
    for i, group in enumerate(services):
        load = sum(e.prefilling for e in group) / (len(group) * cfg.prefill_limit)
        score = (math.log2(cfg.weights[i]) + cfg.prefill_bs_weight * (1 - load)
                 + cfg.cache_hit_weight * hits[i])
        if policy == "length_aware":
            # Replicate the original short/long service pair in alternating order.
            accept, prefer = ranges[i % 2]
            if not accept[0] <= n <= accept[1]:
                continue
            if load > 0.6 and not prefer[0] <= n <= prefer[1]:
                continue
            score += cfg.length_affinity_weight * affinity(n, accept, prefer, max(hits))
        scores[i] = score
    return _draw(scores, u, len(scores), 2.0)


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
    return _draw(scores, u, k, 2.0)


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
    return _draw(scores, u, max(5, math.isqrt(count)), math.e)


def choose_bucket(policy: str, n: int, engines: list[Load], cfg: PolicyConfig, u: float) -> int:
    """Choose a queue on the selected service, before admission."""
    if not engines or n < 1:
        raise ValueError("expected at least one engine and a positive input length")
    if policy == "cache-aware-batching":
        return _cache_bucket(engines, cfg, u)
    if policy == "length-aware-batching":
        return _length_bucket(n, engines, cfg, u)
    raise ValueError(f"policy {policy!r} does not use per-engine buckets")

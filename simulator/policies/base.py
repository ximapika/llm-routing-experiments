"""Shared load snapshots, admission settings and paired weighted draws."""
from __future__ import annotations

from dataclasses import dataclass
import math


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


def draw(scores: dict[int, float], u: float, top_k: int, base: float) -> int:
    """Sample exponentiated scores, using engine id for deterministic top-K ties."""
    candidates = sorted(scores, key=scores.get, reverse=True)[:top_k]
    peak = scores[candidates[0]]
    return lottery([(i, base ** (scores[i] - peak)) for i in sorted(candidates)], u)

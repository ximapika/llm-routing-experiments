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
    # The legacy mode preserves the original benchmark. In revised runs the
    # two observation switches are varied independently of policy semantics.
    revised: bool = False
    estimated: bool = False
    reported: bool = False
    report_ms: float = 1000.
    report_delay_ms: float = 0.
    prefix_ttl_ms: float = 900_000.
    service_order: tuple[float, ...] | None = None
    length_window: tuple[float, float, float, float, float] | None = None
    extension_e: float = 100.
    extension_f: float = 100.
    length_steal_after: int = 0
    batch_queue_size: int = 10
    dynamic_sorted: bool = False
    # PrePdPrefillScheduler defaults. The estimator's chunk is independent
    # of the physical prefill step size used by the timing model.
    pd_budget: bool = True
    pd_score_token_ref: int | None = None
    pd_chunk_size: int = 4096
    pd_slo_a: float = 2.
    pd_slo_b: float = 2.
    pd_sample_ratio: float = .1
    pd_min_sample: int = 3
    pd_max_sample: int = 16

    def __post_init__(self):
        if len(self.weights) < 2 or any(not math.isfinite(w) or w <= 0 for w in self.weights):
            raise ValueError("expected at least two positive deployment weights")
        if min(self.prefill_limit, self.prefill_token_limit) <= 0 or self.length_split <= 1:
            raise ValueError("positive prefill limits and length_split > 1 required")
        if self.top_k_buckets is not None and self.top_k_buckets < 1:
            raise ValueError("top_k_buckets must be positive")
        if not all(math.isfinite(x) and x >= 0 for x in
                   (self.report_ms, self.report_delay_ms, self.prefix_ttl_ms)) or not self.prefix_ttl_ms:
            raise ValueError("report intervals must be nonnegative and prefix TTL positive")
        if self.service_order is not None and (len(self.service_order) != len(self.weights)
                                              or not all(map(math.isfinite, self.service_order))):
            raise ValueError("expected one finite order value per service")
        if not (0 <= self.extension_e <= 100 and 0 <= self.extension_f <= 100):
            raise ValueError("length window extensions must be percentages in [0, 100]")
        if self.length_window is not None:
            z, a, b, c, d = self.length_window
            if not all(map(math.isfinite, self.length_window)) or not (d > z and b >= a >= 0 and c >= 0):
                raise ValueError("invalid length window (Z, A, B, C, D)")
        if self.batch_queue_size <= 0 or self.length_steal_after < 0:
            raise ValueError("invalid queue size or length stealing threshold")
        if not all(math.isfinite(x) for x in (self.pd_slo_a, self.pd_slo_b, self.pd_sample_ratio)):
            raise ValueError("PD estimator and sampling parameters must be finite")
        for v in (self.pd_chunk_size, self.pd_min_sample, self.pd_max_sample,
                  self.pd_score_token_ref if self.pd_score_token_ref is not None else 0):
            if not isinstance(v, int) or not -(2**31) <= v < 2**31:
                raise ValueError("PD integer settings must fit a Java int")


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

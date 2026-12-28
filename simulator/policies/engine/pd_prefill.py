"""PD prefill placement with all live instances serving.

The API chooses a target and immediately predicts its next capacity. Turbo
publishes the physical engine's capacity separately. There are no inferred
backend capacity frames: callers can provide actual frames through report().
Times are milliseconds from replay start, with timer ticks before tied events.
"""
from __future__ import annotations

import math
from random import Random

from ..base import Load, PolicyConfig

MAX_INT = 2**31 - 1
EMPTY = (MAX_INT, 0)
FLUSH_MS = 100
RENEW_MS = 15_000
CHECK_MS = 2_000
STALE_MS = 15_000


def _int32(v):
    return (v + 2**31) % 2**32 - 2**31


def _bound(v):
    # Redis reads a negative signed Java int, including a stale -1, as unbounded.
    v = _int32(v)
    return MAX_INT if v < 0 else v


def _ceil_int(x):
    return math.ceil(min(MAX_INT, max(-2**31, x)))


def sample_size(count, ratio, minimum, maximum):
    minimum = max(1, minimum)
    return min(count, max(minimum, min(maximum, _ceil_int(count * ratio))))


def load_score(len1, len2, ref):
    ref = max(1, ref)
    return ref - min(ref, len1) + min(ref, len2)


def feasible(n, len1, len2):
    return n <= len1 or n >= len2


def fallback_penalty(n, len1, len2):
    return min(n - len1 if n > len1 else math.inf,
               len2 - n if n < len2 else math.inf)


def predict_after_insert(len1, len2, n, chunk=4096, a=2., b=2.):
    """PrefillBudgetEstimator.predictAfterInsert, including read-back normalization."""
    if chunk <= 0:
        return len1, len2
    len1, len2 = _bound(len1), _bound(len2)
    steps = max(1, math.ceil(max(0, n) / chunk))
    if not (len2 > 0 and n >= len2):
        slo = _int32(max(0, _ceil_int((a - 1) * steps + b)) * chunk)
        head = max(0, _int32(len1 - steps * chunk))
        len1 = slo if len1 == MAX_INT else min(head, slo)
    if a > 1:
        old = b + (a - 1) * math.ceil(len2 / chunk) if len2 > 0 else b
        new = old + steps
        minimum = _ceil_int((new - b) / (a - 1)) if new > b else 0
        len2 = (minimum - 1) * chunk + 1 if minimum > 1 else 0
    return _bound(len1), _bound(len2)


class Capacity:
    """One Turbo instance's local bounds and the API-visible budget."""

    def __init__(self):
        self.local = self.visible = EMPTY
        self.flush = self.expiry = math.inf
        self.renew = RENEW_MS

    def read(self, now):
        # Advance only on events. A dirty upload overwrites even a prediction
        # made after the local update but before the 100 ms flush.
        if now >= self.expiry:
            self.local = EMPTY
            interval = math.ceil(STALE_MS / CHECK_MS) * CHECK_MS
            self.expiry += (1 + (now - self.expiry) // interval) * interval
            self.flush = now
        if now >= self.renew or now >= self.flush:
            self.visible = self.local
            self.flush = math.inf
            self.renew = (now // RENEW_MS + 1) * RENEW_MS
        return self.visible

    def empty(self, now):
        """The actual engine just finished its last admitted prefill."""
        self.read(now)
        self.local = EMPTY
        self.flush = (now // FLUSH_MS + 1) * FLUSH_MS

    def report(self, now, *, len1=None, len2=None):
        """Accept either or both bounds from a real backend control frame."""
        if len1 is None and len2 is None:
            return
        self.read(now)
        self.local = (self.local[0] if len1 is None else _bound(len1),
                      self.local[1] if len2 is None else _bound(len2))
        self.flush = (now // FLUSH_MS + 1) * FLUSH_MS
        self.expiry = math.ceil((now + STALE_MS) / CHECK_MS) * CHECK_MS


class PDPlacement:
    """The non-reserve path of PrePdPrefillScheduler, local to one service."""

    def __init__(self, count, cfg: PolicyConfig, request_limit, token_limit):
        self.cfg = cfg
        self.request_limit = request_limit
        self.ref = token_limit if cfg.pd_score_token_ref is None else cfg.pd_score_token_ref
        self.capacities = [Capacity() for _ in range(count)]
        self.overloaded = self.rejected = self.fallbacks = 0
        self.observe_candidates = None

    def choose(self, n: int, loads: list[Load], draw: float, now: float) -> int:
        cfg = self.cfg
        if len(loads) != len(self.capacities) or not loads:
            raise ValueError("PD needs one load snapshot per engine")
        bounds = [c.read(now) for c in self.capacities]
        ids = [i for i, e in enumerate(loads)
               if (self.request_limit <= 0 or e.running < self.request_limit)
               and e.prefilling < cfg.prefill_limit and e.prefill_tokens < cfg.prefill_token_limit]
        if not ids:
            self.overloaded += 1
            totals = [e.running + e.prefilling + e.prefill_tokens for e in loads]
            least = min(totals)
            ids = [i for i, total in enumerate(totals) if total == least]

        def rank(i):
            e = loads[i]
            return load_score(*bounds[i], self.ref), e.prefilling, e.running, e.prefill_tokens, i

        eligible = [i for i in ids if feasible(n, *bounds[i])]
        self.rejected += len(ids) - len(eligible)
        if eligible:
            k = sample_size(len(eligible), cfg.pd_sample_ratio, cfg.pd_min_sample, cfg.pd_max_sample)
            sample = Random(draw).sample(eligible, k) if k < len(eligible) else eligible
            chosen = min(sample, key=rank)
        else:
            # Do not sample or reintroduce overloaded engines in the fallback.
            self.fallbacks += 1
            chosen = min(ids, key=lambda i: (fallback_penalty(n, *bounds[i]), rank(i)))

        if self.observe_candidates is not None:
            # Compare on this exact snapshot, before writing a prediction.
            best = min(eligible, key=rank) if eligible else chosen
            self.observe_candidates(now, len(eligible), k if eligible else 0, chosen != best)

        # Scheduling charges the initial bucket before admission or stealing,
        # using the full prompt rather than any predicted KV savings.
        self.capacities[chosen].visible = predict_after_insert(
            *bounds[chosen], n, cfg.pd_chunk_size, cfg.pd_slo_a, cfg.pd_slo_b)
        return chosen

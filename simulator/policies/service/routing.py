"""Choose the destination service from the arrival-time snapshots."""
from __future__ import annotations

import math
from struct import iter_unpack

from ..base import Load, PolicyConfig, draw, lottery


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


def _by_load(policy: str, n: int, services: list[list[Load]],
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
    return draw(scores, u, len(scores), 2.0)


# MurmurHash3 x64_128 with seed 0, low 64 bits.
_MASK = (1 << 64) - 1
_C1, _C2 = 0x87C37B91114253D5, 0x4CF5AD432745937F


def _rotate(value, bits):
    return ((value << bits) | (value >> (64 - bits))) & _MASK


def _mix(value, first, bits, second):
    return (_rotate((value * first) & _MASK, bits) * second) & _MASK


def _fmix(h):
    h = ((h ^ (h >> 33)) * 0xFF51AFD7ED558CCD) & _MASK
    h = ((h ^ (h >> 33)) * 0xC4CEB9FE1A85EC53) & _MASK
    return h ^ (h >> 33)


def _murmur_low(data):
    h1 = h2 = 0
    end = len(data) // 16 * 16
    for k1, k2 in iter_unpack("<QQ", data[:end]):
        h1 ^= _mix(k1, _C1, 31, _C2)
        h1 = ((_rotate(h1, 27) + h2) * 5 + 0x52DCE729) & _MASK
        h2 ^= _mix(k2, _C2, 33, _C1)
        h2 = ((_rotate(h2, 31) + h1) * 5 + 0x38495AB5) & _MASK
    h1 ^= _mix(int.from_bytes(data[end:end + 8], "little"), _C1, 31, _C2)
    h2 ^= _mix(int.from_bytes(data[end + 8:], "little"), _C2, 33, _C1)
    h1 ^= len(data)
    h2 ^= len(data)
    h1 = (h1 + h2) & _MASK
    h2 = (h2 + h1) & _MASK
    return (_fmix(h1) + _fmix(h2)) & _MASK


def hash32(value: str) -> int:
    """First 32 bits of a UTF-16LE hash, interpreted as a signed integer."""
    low = _murmur_low(value.encode("utf-16le", errors="surrogatepass")) & 0xFFFFFFFF
    return low if low < 1 << 31 else low - (1 << 32)


def _hrw_score(bucket, service_id, weight):
    h = _murmur_low(bucket.to_bytes(4, "little") + service_id.encode())
    return -math.log(((h >> 12) + 0.5) / (1 << 52)) / weight


def observe_prefill(state, now, job):
    """Record only completed prefill work. Use five-second buckets."""
    observe_uncached(state, now, job.service, job.req.input_tokens - job.reused)


def observe_uncached(state, now, service, tokens):
    buckets = state.setdefault("uncached", {})
    counts = buckets.setdefault(int(now // 5000), {})
    counts[service] = counts.get(service, 0) + tokens


def _balanced(cfg, hits, state, now, u):
    current = int(now // 5000)
    totals = [0] * len(hits)
    buckets = state.setdefault("uncached", {})
    for key in list(buckets):
        if key <= current - 6:
            del buckets[key]
        elif key <= current:
            for i, count in buckets[key].items():
                totals[i] += count
    # TPM normalization cancels when converting to deployment shares.
    total, weight = sum(totals), sum(cfg.weights)
    alpha = min(1.0, max(0.0, (max(hits) - 0.25) / 0.30))
    shares = []
    for i, w in enumerate(cfg.weights):
        target = w / weight
        actual = totals[i] / total if total else target
        dev = min(1.0, max(-1.0, (target - actual) / target))
        exponent = alpha * cfg.cache_hit_weight * hits[i] + (1 - alpha) * 2 * dev
        shares.append((i, target * 2 ** exponent))
    return lottery(shares, u)


def choose_service(policy, req, services, cfg, u, state):
    """Use a fresh state per replay. IDs and priority order follow service index."""
    if policy in ("weighted", "cache_aware", "length_aware"):
        return _by_load(policy, req.input_tokens, services, cfg, u)
    if not services or len(services) != len(cfg.weights) or not all(services):
        raise ValueError("one nonempty set of engines per service weight required")
    if policy == "bin_pack":
        order = cfg.service_order
        eligible = []
        for i, group in enumerate(services):
            utilization = sum(e.prefilling for e in group) / (cfg.prefill_limit * len(group))
            if not any(e.queued for e in group) and utilization < 0.6:
                if not cfg.revised and order is None:
                    return i
                eligible.append(i)
        if eligible:
            # Unconfigured services all belong to the same priority tier.
            if order is not None:
                first = min(order[i] for i in eligible)
                eligible = [i for i in eligible if order[i] == first]
            return lottery([(i, cfg.weights[i]) for i in eligible], u)
    elif policy in ("cache_aware_pure", "cache_aware_balanced"):
        hits = [max(e.hit for e in group) for group in services]
        if policy == "cache_aware_balanced":
            return _balanced(cfg, hits, state, state.get("now_ms", req.arrival_ms), u)
        best = max(hits)
        if best >= 1:
            return lottery([(i, w) for i, w in enumerate(cfg.weights) if hits[i] == best], u)
        return lottery([(i, w * 2 ** (cfg.cache_hit_weight * hits[i]))
                        for i, w in enumerate(cfg.weights)], u)
    elif policy == "user_weighted":
        if req.user_location is not None:
            return lottery(list(enumerate(cfg.weights)), req.user_location)
    elif policy == "session_affinity_hrw":
        bucket = req.affinity_bucket
        if bucket is not None and 0 <= bucket < 100_000:
            return min(range(len(services)), key=lambda i: (
                _hrw_score(bucket, f"service-{i}", cfg.weights[i]), f"service-{i}"))
    else:
        raise ValueError(f"unknown extra traffic strategy {policy!r}")
    state["weighted_fallbacks"] = state.get("weighted_fallbacks", 0) + 1
    return lottery(list(enumerate(cfg.weights)), u)

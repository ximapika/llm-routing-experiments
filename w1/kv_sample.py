"""Sample intact W1 prefix groups without retiming or pre-populating the replay cache."""
from __future__ import annotations

from collections import Counter
import hashlib
import math

import numpy as np

from simulator.constants import PAGE
from .workload import window_metadata

PREFIX_TOKENS = (4096, 8192, 12288, 16384)
MAX_GROUP_SIZE = 64
DEFAULT_CANDIDATES = 16


def _group_keys(rows):
    # A page ID in the window's PrefixIndex encodes its entire ancestry.
    keys = ["rid:" + r.request_id for r in rows]
    pending = range(len(rows))
    for depth in PREFIX_TOKENS:
        slot = depth // PAGE - 1
        current = {i: f"prefix:{depth}:{rows[i].pages[slot]}"
                   for i in pending if rows[i].input_tokens >= depth}
        sizes = Counter(current.values())
        pending = []
        for i, key in current.items():
            if sizes[key] > MAX_GROUP_SIZE:
                pending.append(i)
            else:
                keys[i] = key
    # Shorter prompts and any remaining oversized families keep their request keys.
    return keys


def _select(rows, start, warmup_ms, fraction, seed, candidates):
    keys = _group_keys(rows)
    codes = {key: i for i, key in enumerate(dict.fromkeys(keys))}
    group = np.array([codes[k] for k in keys])
    at = np.array([r.arrival_ms - start for r in rows])
    warm = at < warmup_ms
    warm_target = round(fraction * int(warm.sum()))
    scored_target = round(fraction * len(rows)) - warm_target
    if scored_target < 1:
        raise ValueError("W1 sampling leaves no scored requests. Increase --sample-fraction.")
    warm_sizes = np.bincount(group[warm], minlength=len(codes)).tolist()
    scored_sizes = np.bincount(group[~warm], minlength=len(codes)).tolist()
    lengths = np.array([(r.input_tokens, r.output_tokens) for r in rows], dtype=np.int64)
    totals = lengths.sum(axis=0)
    minutes = (at // 60_000).astype(int)
    bins = np.bincount(minutes)
    encoded = [key.encode() for key in codes]
    best = None
    for trial in range(candidates):
        salt = f"w1:{seed}:{trial}:".encode()
        # Stable order, including ties, matches the original traffic-only experiment.
        order = sorted(range(len(codes)),
                       key=lambda i: hashlib.sha256(salt + encoded[i]).digest()[:8])
        remaining_warm, remaining_scored = warm_target, scored_target
        chosen = np.zeros(len(codes), dtype=bool)
        for i in order:
            if warm_sizes[i] <= remaining_warm and scored_sizes[i] <= remaining_scored:
                chosen[i] = True
                remaining_warm -= warm_sizes[i]
                remaining_scored -= scored_sizes[i]
            if not remaining_warm and not remaining_scored:
                break
        if remaining_warm or remaining_scored:
            continue
        keep = chosen[group]
        # Compare token volumes and minute counts only. No replay outcomes enter the choice.
        loss = np.abs(lengths[keep].sum(axis=0) / totals - fraction).sum()
        loss += np.abs(np.bincount(minutes[keep], minlength=len(bins)) - fraction * bins).sum() / len(rows)
        if best is None or loss < best[0]:
            best = float(loss), trial, keep
        if loss == 0:
            break
    if best is None:
        raise ValueError("No intact W1 prefix-group candidate met the warmup and total quotas. "
                         "Try more --candidates or a different --sample-fraction.")
    loss, trial, keep = best
    selected = [r for r, take in zip(rows, keep) if take]
    return selected, dict(groups=len(codes), largest_group=max(Counter(keys).values()),
                          chosen_candidate=trial, profile_distance=loss,
                          warmup_requests=warm_target, scored_requests=scored_target)


def sample_windows(data, warmup_ms, fraction, seed=0, candidates=DEFAULT_CANDIDATES, *,
                   estimated_ids=None):
    """Filter already indexed rows. Quotas and prefix IDs are local to each cold start."""
    if not math.isfinite(fraction) or not 0 < fraction <= 1:
        raise ValueError("Expected 0 < --sample-fraction <= 1")
    if type(candidates) is not int or candidates < 1:
        raise ValueError("--candidates must be a positive integer")
    sampled, details = [], []
    for rows, meta in data:
        start, end = meta["start_ms"], meta["end_ms"]
        selected, info = _select(rows, start, warmup_ms, fraction, seed, candidates)
        # Mixed page-hash/message traces need provenance from load_windows for an exact count.
        estimated = meta.get("message_estimates")
        if estimated_ids is not None:
            estimated = sum(r.request_id in estimated_ids for r in selected)
        elif estimated == len(rows):
            estimated = len(selected)
        elif estimated and len(rows) != len(selected):
            estimated = None
        current = window_metadata(selected, start, end, warmup_ms, estimated)
        sampled.append((selected, current))
        details.append(dict(info, source_requests=len(rows), source_fingerprint=meta["fingerprint"],
                            source_input_tokens=meta["input_tokens"], source_output_tokens=meta["output_tokens"]))
    return sampled, dict(method="adaptive_prefix_group", fraction=fraction, seed=seed,
                         candidates=candidates, prefix_tokens=list(PREFIX_TOKENS),
                         max_group_size=MAX_GROUP_SIZE, windows=details)

"""A matched W2 subsample that retains long shared-prefix groups within each window."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import replace

import numpy as np

from .analyze import counts, describe, reusable_tokens
from .workload import BLOCK, LONG, SHORT, prepare_windows, sample_indices

DEPTH = LONG // BLOCK
METHOD = "long_prefix_group_32k"


def long_groups(rows, spec):
    """Equal full paths through block 128. One group can straddle the warmup boundary."""
    groups = defaultdict(lambda: ([], []))
    for i, (_, at, n, chain) in enumerate(rows):
        if n >= LONG:
            if len(chain) < DEPTH:
                raise ValueError("Incomplete long input prefix")
            groups[chain[:DEPTH]][int(at >= spec.warmup_ms)].append(i)
    return list(groups.values())


def _fill(groups, order, quota):
    # Draw groups, not individual anchors. A large group should not be more
    # likely to enter the draw just because it has more possible anchors.
    selected = [[], []]
    for k in order:
        if all(len(selected[p]) + len(groups[k][p]) <= quota[p] for p in (0, 1)):
            for p in (0, 1):
                selected[p].extend(groups[k][p])
            if all(len(selected[p]) == quota[p] for p in (0, 1)):
                return selected
    # Degenerate traces may not admit exact quotas in whole groups. Keep
    # chronological prefixes for the last partial groups, and report these.
    for k in order:
        for p in (0, 1):
            left = quota[p] - len(selected[p])
            if left > 0 and groups[k][p] and groups[k][p][0] not in selected[p]:
                selected[p].extend(groups[k][p][:left])
    if any(len(selected[p]) != quota[p] for p in (0, 1)):
        raise ValueError("Not enough long requests")
    return selected


def _profile(times, lengths, indices, minutes):
    # Only arrival and prompt length enter this loss. No cache, engine or
    # policy outcomes, and no view of a replay from another sample.
    ix = np.asarray(indices, dtype=np.int64)
    n = lengths[ix]
    bins = (times[ix] // 60_000).astype(int)
    time = np.bincount(bins, minlength=minutes)
    load = np.bincount(bins, weights=n, minlength=minutes)
    hist = np.bincount(n // 8192, minlength=lengths.max() // 8192 + 1)
    return np.concatenate((time / len(ix), load / n.sum(), hist / len(ix), [n.mean() / 32768]))


def select(rows, spec, window, candidates=128, *, groups=None):
    """Keep the exact short/middle requests and phase counts of W2 for this seed."""
    if candidates <= 0:
        raise ValueError("Expected positive candidate count")
    control = sample_indices(rows, spec)
    if groups is None:
        groups = long_groups(rows, spec)
    times = np.array([r[1] for r in rows])
    lengths = np.array([r[2] for r in rows])
    unchanged = [i for i in control if lengths[i] < LONG]
    quota = [sum(lengths[i] >= LONG and (times[i] >= spec.warmup_ms) == p for i in control)
             for p in (0, 1)]
    if not sum(quota) or spec.sample_denominator == 1:
        return control, control, dict(profile_distance=0., chosen_candidate=0)
    duration = spec.sampling_ms if window == 0 else spec.window_ms * spec.windows - spec.sampling_ms
    minutes = (duration + 59999) // 60_000
    targets = {p: _profile(times, lengths, np.flatnonzero(
        (lengths >= LONG) & ((times >= spec.warmup_ms) == p)), minutes)
        for p in (0, 1) if quota[p]}
    rng = np.random.default_rng([spec.sample_seed % (1 << 64), window])
    best = None
    for draw in range(candidates):
        sample = _fill(groups, rng.permutation(len(groups)), quota)
        loss = sum(quota[p] * np.abs(_profile(times, lengths, sample[p], minutes) - target).sum()
                   for p, target in targets.items()) / sum(quota)
        if best is None or loss < best[0]:
            best = (float(loss), draw, sample)
    loss, draw, chosen = best
    selected = sorted(unchanged + chosen[0] + chosen[1])
    if len(set(selected)) != len(control) or len(selected) != len(control):
        raise ValueError("Mismatched experiment and control counts")
    return control, selected, dict(profile_distance=loss, chosen_candidate=draw)


def _history(data, spec, full_history):
    selected = reusable_tokens(data)
    if np.any(selected > full_history):
        raise ValueError("A subset cannot have more history than the original trace")
    n = data.lengths
    scored = data.arrival >= spec.warmup_ms
    result = {}
    for name, mask in (("all", scored), ("short", n <= SHORT), ("long", n >= LONG),
                       ("middle", (n > SHORT) & (n < LONG))):
        take = scored & mask
        result[name] = dict(**counts(n[take], selected[take]),
                            full_history_tokens=int(full_history[take].sum()),
                            high_reuse_requests=int((selected[take] >= .8 * n[take]).sum()))
    return result


def _bursts(data, spec):
    keep = data.arrival >= spec.warmup_ms
    sec = ((data.arrival[keep] - spec.warmup_ms) // 1000).astype(int)
    size = (spec.scored_ms + 999) // 1000
    return (np.bincount(sec, minlength=size),
            np.bincount(sec, weights=data.lengths[keep], minlength=size))


def describe_sample(full, selected, histories, groups, spec):
    """Pool replay histories. No request IDs or prefix bytes are exported."""
    all_groups = Counter(chosen=0, partial=0, multi_request_long_rows=0, long_rows=0, largest=0)
    windows = []
    for original, sample, history, families in zip(full, selected, histories, groups):
        keep = set(sample.ids)
        ix = np.array([i for i, uid in enumerate(original.ids) if uid in keep], dtype=int)
        if ([original.ids[i] for i in ix] != sample.ids or
                not np.array_equal(original.arrival[ix], sample.arrival) or
                not np.array_equal(original.lengths[ix], sample.lengths)):
            raise ValueError("Expected an ordered subset with unchanged arrivals and lengths")
        indices = set(ix)
        for a, b in families:
            size = len(a) + len(b)
            count = sum(i in indices for i in a + b)
            if count:
                all_groups["chosen"] += 1
                all_groups["partial"] += int(count < size)
                all_groups["multi_request_long_rows"] += count if count > 1 else 0
                all_groups["long_rows"] += count
                all_groups["largest"] = max(all_groups["largest"], count)
        windows.append(_history(sample, spec, history[ix]))
    profile = {}
    for band in windows[0]:
        row = {k: sum(w[band][k] for w in windows) for k in windows[0][band]}
        row["potential_pct"] = 100*row["reusable_tokens"]/row["input_tokens"] if row["input_tokens"] else None
        row["full_history_pct"] = 100*row["full_history_tokens"]/row["input_tokens"] if row["input_tokens"] else None
        profile[band] = row
    before, after = [[_bursts(d, spec) for d in pair] for pair in (full, selected)]
    traffic = {}
    for j, key in enumerate(("rps", "input_tokens_s")):
        # Compare each interval's fraction of total demand, independently of scale.
        def dist(values):
            totals = np.concatenate([np.add.reduceat(x[j], np.arange(0, len(x[j]), 60))
                                     for x in values])
            return totals / totals.sum()
        b = np.concatenate([x[j] for x in after])
        traffic[key] = dict(mean=float(b.mean()), p95=float(np.percentile(b, 95)), peak=float(b.max()),
                            minute_tv_pct=float(50*np.abs(dist(before)-dist(after)).sum()))
    lengths = np.concatenate([d.lengths[d.arrival >= spec.warmup_ms] for d in selected])
    return dict(lengths=describe(lengths), bands=profile, windows=windows, traffic=traffic,
                long_groups_including_warmup=dict(all_groups))


def paired_samples(raw, excluded, base, seeds, candidates):
    full = prepare_windows(raw, base, excluded)
    histories = [reusable_tokens(d) for d in full]
    groups = [long_groups(rows, base) for rows in raw]
    # Audit group integrity within the original sampling intervals even when
    # the same prefix spans their boundary in the continuous replay.
    families = groups
    if base.windows == 1:
        offset = len(raw[0])
        shifted = [([i + offset for i in a], [i + offset for i in b]) for a, b in groups[1]]
        families = [groups[0] + shifted]
    original = describe_sample(full, full, histories, families, base)
    for seed in seeds:
        spec = replace(base, sample_seed=seed)
        parts, choices = ([], []), []
        for w, rows in enumerate(raw):
            old, new, detail = select(rows, spec, w, candidates, groups=groups[w])
            choices.append(detail)
            for arm, ix in zip(parts, (old, new)):
                arm.append([rows[i] for i in ix])
        pairs = tuple(prepare_windows(arm, spec, excluded) for arm in parts)
        profiles = [describe_sample(full, arm, histories, families, spec) for arm in pairs]
        yield spec, pairs, dict(original=original, control=profiles[0], grouped=profiles[1],
                                selection=choices, candidates=candidates)

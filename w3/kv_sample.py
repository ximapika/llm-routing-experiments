"""Fixed-quota W3 sampling on an already indexed, time-ordered window."""
from collections import defaultdict
from hashlib import sha256
from statistics import fmean

PAGE = 16
DEPTHS = (256, 512, 1024, 2048, 3072, 4096, 8192, 12288, 16384)
MAX_GROUP = 64
WARM = 120000
WINDOW = 600000
FRACTION = 0.35
CANDIDATES = 128


def families(rows, max_group=MAX_GROUP):
    """Use page IDs encoding prefix ancestry. Never divide by arrival phase."""
    if max_group < 1:
        raise ValueError("max_group must be positive")
    groups = []

    def emit_or_split(ix, level):
        # At the root, even a small window can contain unrelated families.
        if level and len(ix) <= max_group:
            groups.append(ix)
            return
        if level >= len(DEPTHS):
            groups.extend([i] for i in ix)
            return
        depth = DEPTHS[level]
        sub = defaultdict(list)
        short = []
        for i in ix:
            r = rows[i]
            if r.input_tokens < depth:
                short.append(i)
            else:
                sub[r.pages[depth // PAGE - 1]].append(i)
        if short:
            if level and len(short) <= max_group:
                groups.append(short)
            else:
                groups.extend([i] for i in short)
        for child in sub.values():
            emit_or_split(child, level + 1)

    emit_or_split(list(range(len(rows))), 0)
    assert sorted(i for g in groups for i in g) == list(range(len(rows)))
    return sorted(groups, key=lambda g: g[0])


def sample(rows, groups, seed, fraction=FRACTION, candidates=CANDIDATES):
    """Choose an intact mask by traffic volumes and timing, preserving source order."""
    if not 0 < fraction <= 1 or not rows or type(candidates) is not int or candidates < 1:
        raise ValueError("Invalid sampling parameters")
    if (any(not 0 <= r.arrival_ms < WINDOW for r in rows)
            or any(a.arrival_ms > b.arrival_ms for a, b in zip(rows, rows[1:]))):
        raise ValueError("Expected ordered relative arrival times in the W3 window")
    warm = [r.arrival_ms < WARM for r in rows]
    warm_target = round(fraction * sum(warm))
    score_target = round(fraction * len(rows)) - warm_target
    if score_target < 1:
        raise ValueError("No scored requests")
    sizes = [sum(warm[i] for i in g) for g in groups]
    ids = [",".join(str(rows[i].request_id) for i in g).encode() for g in groups]

    def profile(ix):
        minutes = [0] * (WINDOW // 60000)
        # Scored input, scored decode, warmup input, warmup decode.
        volumes = [0] * 4
        for i in ix:
            r = rows[i]
            minutes[int(r.arrival_ms // 60000)] += 1
            j = 2 * int(warm[i])
            volumes[j] += r.input_tokens
            volumes[j + 1] += r.output_tokens - 1
        return minutes, volumes

    mins, totals = profile(range(len(rows)))
    best = None
    for trial in range(candidates):
        salt = f"w3:{seed}:{trial}:".encode()
        order = sorted(range(len(groups)), key=lambda k: sha256(salt + ids[k]).digest()[:8])
        w, n = warm_target, score_target
        ix = []
        for k in order:
            a, b = sizes[k], len(groups[k]) - sizes[k]
            if a <= w and b <= n:
                ix.extend(groups[k])
                w -= a
                n -= b
            if w == n == 0:
                break
        if w or n:
            continue
        m, v = profile(ix)
        loss = sum(abs(a - fraction * b) for a, b in zip(m, mins)) / len(rows)
        loss += sum(weight * abs(a / b - fraction)
                    for weight, a, b in zip((1, 1, .25, .25), v, totals) if b)
        if best is None or loss < best[0]:
            best = (loss, trial, sorted(ix))
    if best is None:
        raise ValueError("Could not meet the two intact-group quotas")
    loss, trial, ix = best
    keep = set(ix)
    assert len(keep) == len(ix) == warm_target + score_target
    assert sum(warm[i] for i in ix) == warm_target
    assert all(sum(i in keep for i in g) in (0, len(g)) for g in groups)
    return [rows[i] for i in ix], dict(
        candidate=trial, loss=loss,
        sample_sha256=sha256(",".join(map(str, ix)).encode()).hexdigest())


def stats(rows):
    """Summarize an ordered sample, measuring potential reuse from an empty store."""
    scored = [r for r in rows if r.arrival_ms >= WARM]
    dec = [r for r in scored if r.output_tokens > 1]
    inp = sum(r.input_tokens for r in scored)
    # Only the selected requests publish pages, immediately after their own lookup.
    # This unlimited, zero-latency store measures an opportunity, not a simulator hit.
    seen = set()
    reusable = 0
    for r in rows:
        if r.arrival_ms >= WARM:
            cap = min(len(r.pages), (r.input_tokens - 1) // PAGE)
            for j in range(cap):
                if r.pages[j] not in seen:
                    break
                reusable += PAGE
        seen.update(r.pages)
    return dict(
        total=len(rows), warmup=len(rows) - len(scored), n=len(scored), n_d=len(dec),
        scored_input=inp, d_input_tokens=sum(r.input_tokens for r in dec),
        d_tokens=sum(r.output_tokens - 1 for r in dec),
        sticky_keys=sum(r.sticky_bucket is not None for r in scored),
        o10_count=sum(r.output_tokens <= 10 for r in dec),
        o64_count=sum(r.output_tokens <= 64 for r in dec),
        o256_count=sum(64 < r.output_tokens <= 256 for r in dec),
        olong_count=sum(r.output_tokens > 256 for r in dec),
        potential_tokens=reusable, potential_pct=100 * reusable / inp if inp else 0.0,
        short_n=sum(r.input_tokens <= 2048 for r in scored),
        long_n=sum(r.input_tokens >= 32768 for r in scored),
        minute_counts=[sum(r.arrival_ms // 60000 == j for r in rows)
                       for j in range(WINDOW // 60000)])


def prepare(rows, seeds):
    """Sample original rows and audit against a same-quota per-request control."""
    seeds = tuple(seeds)
    if not rows or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Expected requests and at least one distinct sampling seed")
    if len({r.request_id for r in rows}) != len(rows):
        raise ValueError("Expected unique request ordinals")
    groups = families(rows)
    singles = [[i] for i in range(len(rows))]
    reference = stats(rows)
    audit = dict(
        source=reference, method="adaptive_prefix", fraction=FRACTION, rate=1,
        max_group=MAX_GROUP, depths=DEPTHS, candidates=CANDIDATES,
        groups=len(groups), largest=max(map(len, groups)),
        shared_groups=sum(len(g) > 1 for g in groups),
        grouped_rows=sum(len(g) for g in groups if len(g) > 1),
        crossing=sum(rows[g[0]].arrival_ms < WARM <= rows[g[-1]].arrival_ms for g in groups),
        samples=[], controls=[])
    data = {}
    for seed in seeds:
        for mode, collection in [("samples", groups), ("controls", singles)]:
            selected, info = sample(rows, collection, seed)
            info.update(stats(selected), sample=seed)
            assert info["total"] == round(FRACTION * len(rows))
            assert info["warmup"] == round(FRACTION * reference["warmup"])
            keep = {r.request_id for r in selected}
            assert [r for r in rows if r.request_id in keep] == selected
            cuts = sum(0 < sum(rows[i].request_id in keep for i in g) < len(g)
                       for g in groups)
            info.update(split_groups=cuts)
            if mode == "samples":
                assert cuts == 0
                data[seed] = selected
            audit[mode].append(info)
    print("prefix potential (%): source, sampled, individual", reference["potential_pct"],
          *(fmean(t["potential_pct"] for t in audit[k]) for k in ("samples", "controls")),
          flush=True)
    return data, audit

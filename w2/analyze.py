"""Analyze W2 length and arrival-time prefix opportunities without timing tables."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import math
from pathlib import Path

import numpy as np

from .workload import BLOCK, LIMIT, LONG, SHORT, Spec, add_arguments, load, resolve_trace, source_info


def reusable_tokens(data):
    """Unlimited shared cache, immediately published by strictly earlier arrivals."""
    segment, depth = data.paths.T
    owner = np.repeat(np.arange(len(data.ids)), np.diff(data.indexes))
    at = data.arrival[owner]
    earliest = np.full(1 + int(segment.max(initial=-1)), np.inf)
    np.minimum.at(earliest, segment, at)
    blocks = np.zeros(len(data.ids), dtype=np.int32)
    np.maximum.at(blocks, owner, np.where(earliest[segment] < at, depth, 0))
    # Exact block multiples need one last full block to compute the first token.
    return np.minimum(blocks, (data.lengths - 1) // BLOCK) * BLOCK


def counts(lengths, reusable):
    return dict(requests=len(lengths), input_tokens=int(lengths.sum(dtype=np.int64)),
                reusable_tokens=int(reusable.sum(dtype=np.int64)))


def compare(full, sample, spec):
    """Separate a change in the selected requests from loss of their history."""
    keep = set(sample.ids)
    index = np.array([i for i, uid in enumerate(full.ids) if uid in keep], dtype=np.int64)
    if (full.meta["start_ms"] != sample.meta["start_ms"]
            or [full.ids[i] for i in index] != sample.ids
            or not np.array_equal(full.arrival[index], sample.arrival)
            or not np.array_equal(full.lengths[index], sample.lengths)):
        raise ValueError("W2 sample must be an ordered subset of the same window")
    all_kv = reusable_tokens(full)
    sampled_kv = all_kv if full is sample else reusable_tokens(sample)
    if np.any(sampled_kv > all_kv[index]):
        raise ValueError("Removing earlier requests increased prefix potential")
    a, b = full.arrival >= spec.warmup_ms, sample.arrival >= spec.warmup_ms
    return {
        "all_requests_full_history": counts(full.lengths[a], all_kv[a]),
        "sampled_requests_full_history": counts(sample.lengths[b], all_kv[index[b]]),
        "sampled_requests_sampled_history": counts(sample.lengths[b], sampled_kv[b]),
    }


def summarize(groups):
    result = {}
    for name in groups[0]:
        row = {k: sum(g[name][k] for g in groups) for k in groups[0][name]}
        row["potential_pct"] = 100 * row["reusable_tokens"] / row["input_tokens"]
        result[name] = row
    original = result["all_requests_full_history"]["potential_pct"]
    matched = result["sampled_requests_full_history"]["potential_pct"]
    sampled = result["sampled_requests_sampled_history"]["potential_pct"]
    result.update(sample_composition_delta_pp=matched-original,
                  removed_history_delta_pp=sampled-matched, total_delta_pp=sampled-original)
    return result


def density(lengths):
    """Request-weighted density of log2(length), correcting both boundaries."""
    support, freq = np.unique(lengths, return_counts=True)
    y = np.log2(support)
    n = freq.sum()
    limit = math.log2(LIMIT)
    x = np.linspace(0, limit, 2049)
    # Scott's rule on the uncompressed requests. Keep at least two grid
    # intervals for a degenerate or nearly constant workload.
    sd = math.sqrt(np.sum(freq*(y-np.average(y, weights=freq))**2)/max(1, n-1))
    h = max(sd*n**(-.2), 2*x[1])
    scale = h * math.sqrt(2)
    mass = np.array([.5*(math.erf((limit-v)/scale)+math.erf(v/scale)) for v in y])
    weights = freq / (mass*n*h*math.sqrt(2*math.pi))
    pdf = np.empty_like(x)
    for i,t in enumerate(x):
        a,b = np.searchsorted(y, (t-9*h, t+9*h))
        pdf[i] = np.sum(weights[a:b] * np.exp(-.5*((y[a:b]-t)/h)**2))
    area = np.sum((pdf[1:]+pdf[:-1])*.5*np.diff(x))
    if not math.isfinite(area) or area <= 0:
        raise ValueError("Could not normalize the length density")
    return x, pdf / area, float(h)


def draw(x, pdf, output):
    from matplotlib import rc_context
    from matplotlib.figure import Figure

    with rc_context({"font.family": "serif", "font.size": 9, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": .6, "xtick.labelsize": 8, "ytick.labelsize": 8}):
        fig = Figure(figsize=(3.5, 2.1), layout="constrained")
        ax = fig.subplots()
        ax.plot(x, pdf, color="#174D78", lw=1.25)
        ticks = range(0,17,2)
        ax.set_xticks(ticks, [str(2**i) if i < 10 else f"{2**(i-10)}K" for i in ticks])
        ax.set(xlim=(0,x[-1]), ylim=(0,max(pdf)*1.08), xlabel="Input length L (tokens)",
               ylabel=r"Density of $\log_2 L$")
        ax.tick_params(width=.6, length=2.5)
        fig.savefig(output / "input_length_density.png", dpi=600)
        fig.savefig(output / "input_length_density.pdf")


def describe(lengths):
    n = len(lengths)
    short, long = int(np.sum(lengths <= SHORT)), int(np.sum(lengths >= LONG))
    ordered = np.sort(lengths)
    return dict(requests=n, input_tokens=int(lengths.sum(dtype=np.int64)),
                short=short, middle=n-short-long, long=long,
                percentiles={str(p): int(ordered[(n*p-1)//100]) for p in (50,90,95,99)})


def write_distribution(output, eligible, sampled):
    # Inclusive bounds make the final partial power-of-two bucket explicit.
    bounds = [1, *(2**b for b in range(9,18)), LIMIT+1]
    before = np.histogram(eligible, bins=bounds)[0]
    after = np.histogram(sampled, bins=bounds)[0]
    with (output / "length_distribution.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["min_tokens", "max_tokens", "eligible", "eligible_pct", "sampled", "sampled_pct"])
        for lo, hi, a, b in zip(bounds, bounds[1:], before, after):
            writer.writerow([lo, hi-1, a, 100*a/len(eligible), b, 100*b/len(sampled)])


def analyze(path, spec, output, workers=2):
    sample, full = load(path, spec, include_full=True)
    analyze_windows(sample, full, spec, output, workers)


def analyze_windows(sample, full, spec, output, workers=2):
    """Analyze the same in-memory sample that the replay will consume."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        groups = list(pool.map(compare, full, sample, [spec]*len(full)))

    def scored(windows):
        return np.concatenate([w.lengths[w.arrival >= spec.warmup_ms] for w in windows])

    before, after = scored(full), scored(sample)
    x, pdf, bandwidth = density(after)
    output.mkdir(parents=True, exist_ok=True)
    write_distribution(output, before, after)
    draw(x, pdf, output)
    common = dict(source=source_info(spec), warmup_ms=spec.warmup_ms, window_ms=spec.window_ms)
    workload = dict(**common, windows=[w.meta for w in sample], eligible=describe(before),
                    sampled=describe(after), density_bandwidth_log2=bandwidth)
    locality = dict(**common, windows=[dict(start_ms=w.meta["start_ms"], **summarize([g]))
                                       for w,g in zip(sample, groups)], pooled=summarize(groups))
    for name, result in (("workload", workload), ("locality", locality)):
        (output / f"{name}.json").write_text(json.dumps(result, indent=2, allow_nan=False) + '\n',
                                             encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--timing-dir", type=Path, help="Accepted for CLI compatibility, never read")
    args = parser.parse_args()
    try:
        args.trace, args.start_ms = resolve_trace(args.trace, args.start_ms, args.window_ms)
        spec = Spec.from_args(args)
    except ValueError as exc:
        parser.error(str(exc))
    analyze(args.trace, spec, args.output, args.workers)
    print(f"Wrote length distribution, density and prefix statistics to {args.output}")


if __name__ == "__main__":
    main()

"""Replay W2 continuously through a prefill-only TP8 pool."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from functools import lru_cache, partial
from itertools import product
import json
from pathlib import Path

import numpy as np

from simulator import matrix as mx
from simulator.modes import DIAGNOSTICS, add_options, progress, scenarios
from simulator.constants import CHUNK
from simulator.efficiency import Meter
from simulator.prefill.grid import _grid
from simulator.prefill.replay import Usage, compile_kernel, open_kernel, pack, replay as replay_prefill, temporary_kernel
from tools.experiment import replay_context, replay_metadata, replay_timing, report_results
from .workload import LONG, SHORT, add_arguments, load, resolve_inputs, source_info

SERVICES = 9
ENGINES_PER_SERVICE = 2
CONFIG = replace(mx.CONFIG, engines_per_service=ENGINES_PER_SERVICE,
                 policy=replace(mx.CONFIG.policy, weights=(1.0,) * SERVICES))
# The C++ selectors number service and engine policies in the same order as W1.
ROUTES, SEEDS = mx.ROUTES, mx.SEEDS
ENGINES = mx.PREFILL_ENGINES
LENGTH_ROUTING = dict(long_services=tuple(range(1, SERVICES)),
                      split=24_576, short_max=49_152, long_min=12_288, weight=5.0)


def length_roles(config):
    # Keep one short-preferring service at each pool size.
    return dict(LENGTH_ROUTING, long_services=tuple(range(1, len(config.policy.weights))))


def replay(lib, grid, data, inputs, route, policy, spec, config=CONFIG):
    return replay_prefill(lib, grid, data, inputs, route, policy, spec,
                          config=config, length_routing=length_roles(config))


def quantiles(arr, ps):
    # Nearest-rank quantiles, indexed from zero.
    loc = [(len(arr)*p-1)//100 for p in ps]
    return [float(x) for x in np.partition(arr, loc)[loc]]


def band_summary(samples, config=CONFIG):
    ttft, queue, execute, tokens, cached = samples
    n = len(tokens)
    return dict(n=n, ttft_p90_ms=quantiles(ttft, [90])[0] if n else None,
                queue_p90_ms=quantiles(queue, [90])[0] if n else None,
                prefill_p90_ms=quantiles(execute, [90])[0] if n else None,
                kv_reuse_pct=100*int(cached.sum())/int(tokens.sum()) if n else None,
                ttft_pass_pct=100*int((ttft <= config.slo_ttft_ms).sum())/n if n else None)


def metrics(samples, counts, efficiency, seconds, config=CONFIG):
    m = band_summary(samples, config)
    m.pop("n")
    for p, value in zip((50,95,99), quantiles(samples[0], (50,95,99))):
        m[f"ttft_p{p}_ms"] = value
    return dict(m, completed_rps=counts['completed']/seconds,
                input_tokens_s=counts['completed_inputs']/seconds, **efficiency)


def score(data, jobs, stats, spec, meter, config=CONFIG):
    first, a, n = jobs['first'], data.arrival, data.lengths
    sel = a >= spec.warmup_ms
    done = (first >= spec.warmup_ms) & (first < spec.window_ms)
    samples = tuple(x[sel] for x in (first-a, jobs['prefill_start']-a, first-jobs['prefill_start'],
                                     n, jobs['reused']))
    counts = dict(requests=int(sel.sum()), tokens=int(samples[3].sum()), cached=int(samples[4].sum()),
                  ttft_pass=int((samples[0] <= config.slo_ttft_ms).sum()), completed=int(done.sum()),
                  completed_inputs=int(n[done].sum()), finished=len(first))
    if counts["requests"] != data.meta["scored"] or counts["tokens"] != data.meta["scored_input_tokens"]:
        raise ValueError("Measurement window mismatch")
    meter.device_ms, meter.flops = stats.device, stats.flops
    engines = len(config.policy.weights) * config.engines_per_service
    eff = meter.results(engines, spec.scored_ms)
    if not eff['gpu_util_pct'] <= 100*stats.busy/(engines*spec.scored_ms)+1e-6 <= 100.00001:
        raise ValueError("GPU utilization exceeds engine occupancy")
    timing = {k: getattr(stats, k) for k,_ in Usage._fields_[3:] if k not in DIAGNOSTICS}
    if not config.multi_prefill:
        for k in ("prefill_steps", "multi_prefill_steps", "max_prefill_batch", "peak_pinned_tokens",
                  "same_step_reused_tokens", "same_step_hits"):
            timing.pop(k, None)
    timing.update(mixed_steps=0, decode_tokens=0)
    return dict(metrics=metrics(samples, counts, eff, spec.scored_ms/1000, config), counts=counts, timing=timing,
                steals=int(np.count_nonzero(sel & (jobs["bucket"] >= 0) & (jobs["engine"] != jobs["bucket"]))),
                diagnostics={k: getattr(stats, k) for k in DIAGNOSTICS},
                drain_ms=max(0., float(first.max())-spec.window_ms)), samples


def init(path, data, spec, timing_dir, config=CONFIG):
    global _lib, _data, _spec, _timing, _meter, _config
    _config = config
    _lib, _data, _spec = open_kernel(path), data, spec
    model, _timing = _grid(timing_dir)
    _meter = Meter(model)
    paired.cache_clear()


@lru_cache(maxsize=2)
def paired(seed):
    return [pack(d, seed) for d in _data]


def trial(key, *, observer=None):
    route, policy, seed = key
    windows, parts, observed = [], [], []
    for data, inputs in zip(_data, paired(seed)):
        jobs, stats = replay(_lib, _timing, data, inputs, route, policy, _spec, _config)
        w, cols = score(data, jobs, stats, _spec, _meter, _config)
        if observer is not None:
            observed.append((data, jobs))
        windows.append(w)
        parts.append(cols)
    samples = [np.concatenate(cols) for cols in zip(*parts)]
    lengths = samples[3]
    masks = {"short": lengths <= SHORT, "middle": (lengths > SHORT) & (lengths < LONG),
             "long": lengths >= LONG}
    by = {k: band_summary([v[mask] for v in samples], _config) for k,mask in masks.items()}
    counts = {k: sum(w["counts"][k] for w in windows) for k in windows[0]["counts"]}
    eff = {k: sum(w["metrics"][k] for w in windows)/len(windows) for k in ("gpu_util_pct","mfu_pct")}
    pooled = metrics(samples, counts, eff, len(windows)*_spec.scored_ms/1000, _config)
    result = dict(traffic=route, batching=policy, seed=seed, windows=windows, metrics=pooled, by_input=by)
    if observer is not None:
        result["blocking"] = observer(observed, _spec)
    return result


def sweep(data, spec, workers, timing_dir, output, *, mode="legacy", config=CONFIG,
          observer=None, sampling=None):
    if workers < 1:
        raise ValueError("workers must be positive")
    if len(data) != spec.windows:
        raise ValueError("Replay window count differs from spec")
    if len(ROUTES) != 8 or len(ENGINES) != 10:
        raise ValueError("Expected 8 routing and 10 engine policies")
    metadata = replay_metadata(timing_dir)
    keys = list(product(ROUTES, ENGINES, SEEDS))
    # Each worker keeps only the most recent paired draws. Schedule by seed.
    order = sorted(keys, key=lambda k: k[2])
    evaluate = partial(trial, observer=observer)
    with temporary_kernel() as path:
        args = (path, data, spec, timing_dir, config)
        name = f"W2 {mode}"
        if workers == 1:
            init(*args)
            results = dict(zip(order, progress(map(evaluate, order), len(order), name)))
        else:
            with ProcessPoolExecutor(workers, mp_context=replay_context(timing_dir),
                                     initializer=init, initargs=args) as pool:
                results = dict(zip(order, progress(pool.map(evaluate, order), len(order), name)))
    profile = dict(workload="W2", mode=mode, windows=[d.meta for d in data], source=source_info(spec),
                   config=asdict(config), rate=1, length_routing=length_roles(config),
                   window_ms=spec.window_ms, warmup_ms=spec.warmup_ms, seeds=SEEDS,
                   traffic=ROUTES, batching=ENGINES, reference=mx.REFERENCE, control=mx.CONTROL,
                   **metadata, prefill_chunk=CHUNK, mixed_prefill_decode=False,
                   decode_simulated=False, runs=[results[k] for k in keys])
    if sampling is not None:
        profile["source"]["sampling"].update(sampling)
    output.mkdir(parents=True, exist_ok=True)
    tmp = output / "results.json.tmp"
    tmp.write_text(json.dumps(profile, separators=(',', ':'), allow_nan=False) + '\n', encoding="utf-8")
    tmp.replace(output / "results.json")


def main(*, full=False):
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    add_options(parser)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--timing-dir", type=Path)
    args = parser.parse_args()
    try:
        cases = scenarios(args, CONFIG)
        args.trace, spec = resolve_inputs(args)
        timing = replay_timing(args, auto_fit=full)
        data, eligible = load(args.trace, spec, include_full=full)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    if full:
        from .analyze import analyze_windows
        analyze_windows(data, eligible, spec, args.output, args.workers)
        del eligible
    for mode, config, output in cases:
        sweep(data, spec, args.workers, timing, output, mode=mode, config=config)
        print(f"Wrote {len(ROUTES)*len(ENGINES)} combinations × {len(SEEDS)} seeds to {output / 'results.json'}")
        if full:
            report_results("W2", output)


if __name__ == "__main__":
    main()

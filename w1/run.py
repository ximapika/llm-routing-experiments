"""Run W1 as one continuous 20-minute replay by default."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from itertools import product
import json
import math
import os
import shutil
from pathlib import Path
from statistics import mean

from simulator import page_pool
from simulator.policies.engine import TPS
from simulator.constants import CHUNK, PAGE
from simulator.frontier_cache import CacheReplay
from simulator.frontier.native import make_clock
from simulator.frontier.time import DEFAULT_TIMING_DIR
from simulator.efficiency import Meter, dense_peak
from simulator.policies.engine.tps import TPSReplay
from simulator.matrix import ROUTES, ENGINES, SEEDS, CONFIG, REFERENCE, CONTROL
from simulator.modes import add_options, scenarios, progress
from tools.experiment import replay_context, replay_metadata, replay_timing, report_results
from .kv_sample import DEFAULT_CANDIDATES, sample_windows
from .workload import DEFAULT_MODEL, WINDOW, WARM, load_windows, resolve_trace

TRACE_DIR = Path(__file__).resolve().parent / "trace"
LATENCY = {"ttft": (50, 90, 95, 99), "tpot": (95, 99), "e2e": (95,)}
W1_LATENCY = dict(LATENCY, tpot=(90, 95, 99))


def _metrics(samples, counts, seconds, quantiles):
    """Nearest ranks on request samples, completion-clock throughput and token-weighted reuse."""
    result = {}
    for name, levels in quantiles.items():
        values = sorted(t for window in samples for t in window[name])
        for p in levels:
            rank = math.ceil(len(values) * p / 100)
            result[f"{name}_p{p}_ms"] = values[rank - 1] if values else None
    result.update(completed_rps=counts["completed"] / seconds, output_tokens_s=counts["output"] / seconds,
                  slo_pct=100 * counts["slo"] / counts["requests"],
                  prefix_hit_pct=100 * counts["hits"] / counts["requests"],
                  kv_reuse_pct=100 * counts["cached"] / counts["tokens"])
    return result


def run_window(rows, meta, traffic, batching, seed, native, *, timing_dir=None, warmup_ms=WARM,
               config=CONFIG):
    cls = TPSReplay if batching == TPS else CacheReplay
    sim = cls(config, traffic, batching, seed, model=make_clock(timing_dir))
    meter = Meter(sim.model)
    sim.model.observe_launch = meter
    engines = [e for s in sim.services for e in s.engines]
    if native:
        for engine in engines:
            engine.cache = page_pool.MatrixPool(config.cache_tokens)
    duration = meta["end_ms"] - meta["start_ms"]
    jobs = sim.run(rows, meta["start_ms"], meta["end_ms"], warmup_ms)
    # Latency follows arrivals through drain. Throughput counts completions inside
    # the scored interval, including requests which arrived during warmup.
    measured = [j for j in jobs if j.arrival >= warmup_ms]
    finished = [j for j in jobs if warmup_ms <= j.finish < duration]
    samples = dict(ttft=[j.first - j.arrival for j in measured],
                   tpot=[(j.finish - j.first) / (j.generated - 1) for j in measured if j.generated > 1],
                   e2e=[j.finish - j.arrival for j in measured])
    good = sum(j.first - j.arrival <= config.slo_ttft_ms and
               (j.generated == 1 or (j.finish - j.first) / (j.generated - 1) <= config.slo_tpot_ms)
               for j in measured)
    timing = sim.model.counters
    counts = dict(requests=len(measured), tokens=sum(j.req.input_tokens for j in measured),
                  cached=sum(j.reused for j in measured), hits=sum(j.reused > 0 for j in measured),
                  slo=good, completed=len(finished), output=sum(j.generated for j in finished),
                  ttft_pass=sum(t <= config.slo_ttft_ms for t in samples["ttft"]),
                  tpot_pass=sum(t <= config.slo_tpot_ms for t in samples["tpot"]),
                  tpot_samples=len(samples["tpot"]), decoded=timing["decode_tokens"], finished=len(jobs))
    if (len(rows) != len(jobs) or len(rows) + counts["decoded"] != meta["output_tokens"]
            or counts["requests"] != meta["scored_requests"] or counts["tokens"] != meta["scored_input_tokens"]
            or any(j.generated != j.req.output_tokens or not 0 <= j.reused < j.req.input_tokens or j.reused % PAGE
                   or not j.arrival < j.first <= j.finish for j in jobs)
            or any(e.cache.private or e.cache.reserved or len(e.cache.idle) != len(e.cache.refs)
                   or e.cache.peak > e.cache.capacity for e in engines)):
        raise RuntimeError("replay invariants failed")
    if (timing["prefill_calls"] != len(rows) or
            timing["new_tokens"] != sum(j.req.input_tokens - j.reused for j in jobs)):
        raise ValueError("lost or duplicate prefill tokens")
    if config.multi_prefill:
        steps = timing["prefill_steps"]
        multi = timing["multi_prefill_steps"]
        extra = timing["prefill_chunks"] - steps
        if (timing["frontier_steps"] != steps + timing["decode_steps"] - timing["mixed_steps"]
                or not 0 <= multi <= steps
                or not multi <= extra <= (timing["max_prefill_batch"] - 1) * multi
                or not 0 <= timing["same_step_reused_tokens"] <= sum(j.reused for j in jobs)):
            raise ValueError("inconsistent mixed-step accounting")
    drain = max(0, max(j.finish for j in measured) - duration)
    seconds = (duration - warmup_ms) / 1000
    metrics = _metrics([samples], counts, seconds, LATENCY)
    metrics.update(drained_rps=len(measured) / (seconds + drain / 1000), engine_busy_pct=sim.busy_pct)
    metrics.update(meter.results(len(engines), duration - warmup_ms))
    if metrics["gpu_util_pct"] > sim.busy_pct + 1e-6:
        raise ValueError("device active time exceeds engine occupancy")
    return dict(metrics=metrics, counts=counts, timing=dict(timing), drain_ms=drain,
                diagnostics=sim.diagnostics if config.policy.revised else {},
                steals=sum(j.bucket is not None and j.bucket != j.engine for j in measured),
                evictions=sum(e.cache.evictions for e in engines),
                fallback=sim.route_state.get("weighted_fallbacks", 0),
                **{k: sum(s.state.get(k, 0) for s in sim.services)
                   for k in ("backoffs", "random_bucket", "batch_count")}), samples


def _init(data, warmup_ms, timing_dir, native, config=CONFIG):
    global _data, _warmup, _timing_dir, _native, _config
    _config = config
    _data, _warmup, _timing_dir, _native = data, warmup_ms, timing_dir, native
    if native:
        page_pool.build()


def _worker(task):
    traffic, batching, seed = task
    windows, samples = [], []
    scored_ms = 0
    for rows, meta in _data:
        args = (rows, meta, traffic, batching, seed)
        try:
            result, values = run_window(*args, _native, timing_dir=_timing_dir, warmup_ms=_warmup, config=_config)
        except page_pool.PoolOverflow:
            result, values = run_window(*args, False, timing_dir=_timing_dir, warmup_ms=_warmup, config=_config)
        scored_ms += meta["end_ms"] - meta["start_ms"] - _warmup
        windows.append(result)
        samples.append(values)
    counts = {k: sum(w["counts"][k] for w in windows) for k in windows[0]["counts"]}
    metrics = _metrics(samples, counts, scored_ms / 1000, W1_LATENCY)
    for key in ("engine_busy_pct", "gpu_util_pct", "mfu_pct"):
        metrics[key] = mean(w["metrics"][key] for w in windows)
    return dict(traffic=traffic, batching=batching, seed=seed, windows=windows, metrics=metrics)


def scale_arrivals(data, warmup_ms, rate):
    """Keep the same cohort and source timestamps in metadata, change only the arrival clock."""
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("Expected a positive finite arrival rate multiplier")
    if rate == 1:
        return data, warmup_ms
    scaled = []
    for rows, meta in data:
        start, end = meta["start_ms"], meta["end_ms"]
        current = [replace(r, arrival_ms=(r.arrival_ms - start) / rate) for r in rows]
        scaled.append((current, dict(meta, start_ms=0, end_ms=(end-start)/rate,
                                    source_start_ms=start, source_end_ms=end)))
    return scaled, warmup_ms / rate


def sweep(data, warmup_ms, workers, timing_dir, output, native=True, *, mode="legacy", config=CONFIG,
          rate=1, sampling=None):
    if workers < 1:
        raise ValueError("workers must be positive")
    if sampling is not None and rate != 1:
        raise ValueError("W1 prefix sampling preserves the original arrival clock")
    metadata = replay_metadata(timing_dir)
    data, warmup_ms = scale_arrivals(data, warmup_ms, rate)
    tasks = list(product(ROUTES, ENGINES, SEEDS))
    args = (data, warmup_ms, timing_dir, native and shutil.which(os.environ.get("CXX", "c++")) is not None, config)
    name = f"W1 {mode}"
    if workers == 1:
        _init(*args)
        runs = list(progress(map(_worker, tasks), len(tasks), name))
    else:
        with ProcessPoolExecutor(workers, mp_context=replay_context(timing_dir),
                                 initializer=_init, initargs=args) as pool:
            runs = list(progress(pool.map(_worker, tasks), len(tasks), name))
    windows = [meta for _, meta in data]
    profile = dict(workload="W1", mode=mode, windows=windows, config=asdict(config), rate=rate,
                   window_ms=windows[0]["end_ms"] - windows[0]["start_ms"],
                   warmup_ms=warmup_ms, seeds=SEEDS, traffic=ROUTES, batching=ENGINES,
                   reference=REFERENCE, control=CONTROL, **metadata, prefill_chunk=CHUNK,
                   mixed_prefill_decode=True, decode_simulated=True,
                   dense_tflops=dense_peak(make_clock(timing_dir).grid),
                   utilization_source="model estimates, no hardware telemetry", runs=runs)
    if sampling is not None:
        profile["sampling"] = sampling
    _write_profile(output, profile)
    return profile


def _write_profile(output, profile):
    output.mkdir(parents=True, exist_ok=True)
    tmp = output / "results.json.tmp"
    tmp.write_text(json.dumps(profile, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(output / "results.json")


def _combine_samples(profiles):
    """Give each (sample, scheduler seed) pair one vote in the usual matrix report."""
    first = profiles[0]
    combined = {k: v for k, v in first.items() if k not in ("windows", "runs", "sampling", "seeds")}
    combined.update(window_count=len(first["windows"]), seeds=[], runs=[], samples=[])
    for profile in profiles:
        seed = profile["sampling"]["seed"]
        combined["samples"].append(dict(sampling=profile["sampling"], windows=profile["windows"]))
        combined["seeds"].extend(f"{seed}/{s}" for s in profile["seeds"])
        combined["runs"].extend(dict(row, seed=f"{seed}/{row['seed']}") for row in profile["runs"])
    return combined


def main(*, full=False):
    parser = argparse.ArgumentParser(description=__doc__)
    add_options(parser)
    parser.add_argument("--trace", type=Path,
                        help="Local JSONL file, optionally gzipped, or directory (default: w1/trace)")
    parser.add_argument("--index", type=Path, help="Optional request index for large access logs")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Model filter for access logs")
    parser.add_argument("--start-ms", type=int, help="First window start in ms, inclusive")
    parser.add_argument("--windows", type=int, choices=(1, 2), default=1,
                        help="Independent replays (default 1, use 2 for the historical split)")
    parser.add_argument("--window-ms", type=int,
                        help="Duration of each window in source ms (default 1200000 divided by --windows)")
    parser.add_argument("--warmup-ms", type=int, default=WARM, help="Unscored prefix of each window")
    parser.add_argument("--output", type=Path, default=Path("artifacts/w1"))
    parser.add_argument("--workers", type=int, default=2)
    pressure = parser.add_mutually_exclusive_group()
    pressure.add_argument("--rate", type=float, default=1,
                          help="Scale arrival rate, preserving requests and scaling duration and warmup")
    pressure.add_argument("--sample-fraction", type=float,
                          help="Keep this fraction of W1 requests by prefix group at original arrival times")
    parser.add_argument("--sample-seed", type=int, help="First prefix sampling seed (default 0)")
    parser.add_argument("--samples", type=int, default=1, help="Consecutive prefix sampling seeds")
    parser.add_argument("--candidates", type=int,
                        help=f"Traffic-only candidates per sample and window (default {DEFAULT_CANDIDATES})")
    parser.add_argument("--timing-dir", type=Path)
    parser.add_argument("--python-pool", action="store_true", help="Disable the optional C++17 page cache")
    args = parser.parse_args()
    if args.window_ms is None:
        args.window_ms = WINDOW // args.windows
    if args.sample_fraction is None:
        if args.samples != 1 or args.candidates is not None or args.sample_seed is not None:
            parser.error("--sample-seed, --samples and --candidates require --sample-fraction")
    elif not 0 < args.sample_fraction <= 1:
        parser.error("Expected 0 < --sample-fraction <= 1")
    if args.samples < 1 or (args.candidates is not None and args.candidates < 1):
        parser.error("--samples and --candidates must be positive")
    try:
        if not math.isfinite(args.rate) or args.rate <= 0:
            raise ValueError("Expected a positive finite arrival rate multiplier")
        cases = scenarios(args, CONFIG)
        if args.trace is None:
            args.trace = TRACE_DIR
            local_index = TRACE_DIR / "index" / "requests.jsonl.gz"
            if args.index is None and local_index.is_file():
                args.index = local_index
        trace, start = resolve_trace(args.trace, args.start_ms, args.window_ms, model=args.model)
        estimated_ids = set() if args.sample_fraction is not None else None
        data = load_windows(trace, start, args.window_ms, args.warmup_ms,
                            windows=args.windows, model=args.model, index_path=args.index,
                            estimated_ids=estimated_ids)
        if args.sample_fraction is None:
            inputs = [(data, None)]
        else:
            first = args.sample_seed or 0
            inputs = [sample_windows(data, args.warmup_ms, args.sample_fraction, seed,
                                     args.candidates or DEFAULT_CANDIDATES, estimated_ids=estimated_ids)
                      for seed in range(first, first + args.samples)]
        timing = replay_timing(args, auto_fit=full)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    for mode, config, output in cases:
        profiles = []
        for selected, sampling in inputs:
            folder = output if args.samples == 1 else output / f"sample-{sampling['seed']}"
            if sampling is not None:
                count = sum(len(rows) for rows, _ in selected)
                scored = sum(m["scored_requests"] for _, m in selected)
                print(f"W1 sample {sampling['seed']}: {count} requests, {scored} scored", flush=True)
            profiles.append(sweep(selected, args.warmup_ms, args.workers, timing, folder, not args.python_pool,
                                  mode=mode, config=config, rate=args.rate, sampling=sampling))
        if args.samples > 1:
            _write_profile(output, _combine_samples(profiles))
        print(f"Wrote {len(ROUTES)*len(ENGINES)} combinations × {len(SEEDS)*args.samples} trials "
              f"to {output / 'results.json'}")
    if full:
        for _, _, output in cases:
            report_results("W1", output)


if __name__ == "__main__":
    main()

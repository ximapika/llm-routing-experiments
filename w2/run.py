"""Replay two independent W2 windows through a prefill-only TP8 pool."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import ctypes as ct
from dataclasses import asdict, replace
from functools import lru_cache
import hashlib
from itertools import product
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from common.frontier_time import DEFAULT_TIMING_DIR, timing_metadata
from common.grid import _Grid, _grid, _fields
from common.matrix_efficiency import Meter
from common.pd_draw import install
from common import matrix as mx
from .workload import BLOCK, LONG, SHORT, Spec, add_arguments, load, source_info

SERVICES = 9
ENGINES_PER_SERVICE = 2
CONFIG = replace(mx.CONFIG, engines_per_service=ENGINES_PER_SERVICE,
                 policy=replace(mx.CONFIG.policy, weights=(1.0,) * SERVICES))
# The C++ selectors number service and engine policies in the same order as W1.
ROUTES, SEEDS = mx.ROUTES, mx.SEEDS
ENGINES = tuple(p for p in mx.ENGINES if p != "stage-batching")
LENGTH_ROUTING = dict(long_services=tuple(range(1, SERVICES)),
                      split=24_576, short_max=49_152, long_min=12_288, weight=5.0)
INPUT = np.dtype([(k, 'f8') for k in ('arrival', 'tie', 'service_draw', 'bucket_draw')]
                 + [('input', 'i4')], align=True)
JOB = np.dtype([(k, 'f8') for k in ('first', 'prefill_start', 'admitted')]
               + [(k, 'i4') for k in ('service', 'engine', 'bucket', 'reused')], align=True)


class Settings(ct.Structure):
    _fields_ = (_fields(ct.c_int, "engines policy max_requests max_tokens max_prefills prefill_tokens steal cache_tokens")
                + _fields(ct.c_double, "start stop")
                + _fields(ct.c_int, "traffic services long_mask prefer_split min_long max_short")
                + _fields(ct.c_double, "affinity_weight"))


class Usage(ct.Structure):
    _fields_ = (_fields(ct.c_double, "busy device flops")
                + _fields(ct.c_int, "fallback random_bucket batch_count steals")
                + _fields(ct.c_int64, "prefill_chunks prefill_tokens evicted_blocks peak_tokens"))


def compile_kernel(directory):
    path = Path(directory) / "prefill.so"
    subprocess.run([os.environ.get("CXX", "c++"), "-O3", "-std=c++17", "-ffp-contract=off",
                    "-shared", "-fPIC", str(Path(__file__).with_name("kernel.cpp")),
                    "-o", str(path)], check=True)
    return path


def open_kernel(path):
    lib = ct.CDLL(str(path))
    lib.replay.restype = ct.c_int
    lib.replay.argtypes = [ct.c_int, ct.c_void_p, ct.c_void_p, ct.POINTER(Settings), ct.POINTER(_Grid),
                           ct.c_int, ct.c_void_p, ct.c_void_p, ct.POINTER(Usage), ct.c_char_p, ct.c_int]
    install(lib)
    return lib


def pack(data, seed):
    """Pair the three independent draws by request ID across policies."""
    rows = np.empty(len(data.ids), dtype=INPUT)
    rows['arrival'], rows['input'] = data.arrival, data.lengths
    for key, purpose in [('tie', 'tie'), ('service_draw', 'service'), ('bucket_draw', 'bucket')]:
        rows[key] = [(int.from_bytes(hashlib.sha256(f"{seed}:{uid}:{purpose}".encode()).digest()[:8],
                                    "big") >> 11) / 2**53 for uid in data.ids]
    return rows


def replay(lib, grid, data, inputs, route, policy, spec):
    """A single cold start. Preserve final completions beyond the scoring cutoff."""
    n = len(inputs)
    if not (n and inputs.dtype == INPUT and inputs.flags.c_contiguous
            and data.indexes.shape == (n+1,) and data.indexes[0] == 0
            and data.indexes.dtype == data.paths.dtype == np.int32
            and data.paths.shape == (data.indexes[-1], 2)
            and data.indexes.flags.c_contiguous and data.paths.flags.c_contiguous):
        raise ValueError("Invalid replay arrays")
    nseg = 1 + int(data.paths[:, 0].max(initial=-1))
    if nseg > len(data.paths) or np.any(data.paths < 0):
        raise ValueError("Invalid segment ID or depth")
    roles = LENGTH_ROUTING
    cfg = Settings(ENGINES_PER_SERVICE, ENGINES.index(policy), CONFIG.request_limit, CONFIG.token_limit,
                   CONFIG.policy.prefill_limit, CONFIG.policy.prefill_token_limit, CONFIG.steal_after,
                   CONFIG.cache_tokens, spec.warmup_ms, spec.window_ms, ROUTES.index(route), SERVICES,
                   sum(1 << s for s in roles["long_services"]), roles["split"], roles["long_min"],
                   roles["short_max"], roles["weight"])
    out = np.empty(n, dtype=JOB)
    stats, error = Usage(), ct.create_string_buffer(256)
    rc = lib.replay(n, inputs.ctypes.data, out.ctypes.data, cfg, grid, nseg,
                    data.indexes.ctypes.data, data.paths.ctypes.data, stats, error, len(error))
    if rc:
        raise ValueError(error.value.decode())
    cached = out["reused"]
    new_tokens = data.lengths - cached
    if (np.any(cached < 0) or np.any(cached % BLOCK) or np.any(new_tokens <= 0)
            or stats.prefill_tokens != int(new_tokens.sum()) or stats.peak_tokens > cfg.cache_tokens
            or stats.prefill_chunks != int(((new_tokens + grid.chunk-1)//grid.chunk).sum())):
        raise ValueError("Inconsistent prefill accounting")
    return out, stats


def quantiles(arr, ps):
    # Nearest-rank quantiles, indexed from zero.
    loc = [(len(arr)*p-1)//100 for p in ps]
    return [float(x) for x in np.partition(arr, loc)[loc]]


def band_summary(samples):
    ttft, queue, execute, tokens, cached = samples
    n = len(tokens)
    return dict(n=n, ttft_p90_ms=quantiles(ttft, [90])[0] if n else None,
                queue_p90_ms=quantiles(queue, [90])[0] if n else None,
                prefill_p90_ms=quantiles(execute, [90])[0] if n else None,
                kv_reuse_pct=100*int(cached.sum())/int(tokens.sum()) if n else None,
                ttft_pass_pct=100*int((ttft <= CONFIG.slo_ttft_ms).sum())/n if n else None)


def metrics(samples, counts, efficiency, seconds):
    m = band_summary(samples)
    m.pop("n")
    for p, value in zip((50,95,99), quantiles(samples[0], (50,95,99))):
        m[f"ttft_p{p}_ms"] = value
    return dict(m, completed_rps=counts['completed']/seconds,
                input_tokens_s=counts['completed_inputs']/seconds, **efficiency)


def score(data, jobs, stats, spec, meter):
    first, a, n = jobs['first'], data.arrival, data.lengths
    sel = a >= spec.warmup_ms
    done = (first >= spec.warmup_ms) & (first < spec.window_ms)
    samples = tuple(x[sel] for x in (first-a, jobs['prefill_start']-a, first-jobs['prefill_start'],
                                     n, jobs['reused']))
    counts = dict(requests=int(sel.sum()), tokens=int(samples[3].sum()), cached=int(samples[4].sum()),
                  ttft_pass=int((samples[0] <= CONFIG.slo_ttft_ms).sum()), completed=int(done.sum()),
                  completed_inputs=int(n[done].sum()), finished=len(first))
    if counts["requests"] != data.meta["scored"] or counts["tokens"] != data.meta["scored_input_tokens"]:
        raise ValueError("Measurement window mismatch")
    meter.device_ms, meter.flops = stats.device, stats.flops
    engines = SERVICES * ENGINES_PER_SERVICE
    eff = meter.results(engines, spec.scored_ms)
    if not eff['gpu_util_pct'] <= 100*stats.busy/(engines*spec.scored_ms)+1e-6 <= 100.00001:
        raise ValueError("GPU utilization exceeds engine occupancy")
    timing = {k: getattr(stats, k) for k,_ in Usage._fields_[3:]}
    timing.update(mixed_steps=0, decode_tokens=0)
    return dict(metrics=metrics(samples, counts, eff, spec.scored_ms/1000), counts=counts, timing=timing,
                drain_ms=max(0., float(first.max())-spec.window_ms)), samples


def init(path, data, spec, timing_dir):
    global _lib, _data, _spec, _timing, _meter
    _lib, _data, _spec = open_kernel(path), data, spec
    model, _timing = _grid(timing_dir)
    _meter = Meter(model)
    paired.cache_clear()


@lru_cache(maxsize=2)
def paired(seed):
    return [pack(d, seed) for d in _data]


def trial(key):
    route, policy, seed = key
    windows, parts = [], []
    for data, inputs in zip(_data, paired(seed)):
        jobs, stats = replay(_lib, _timing, data, inputs, route, policy, _spec)
        w, cols = score(data, jobs, stats, _spec, _meter)
        windows.append(w)
        parts.append(cols)
    samples = [np.concatenate(cols) for cols in zip(*parts)]
    lengths = samples[3]
    masks = {"short": lengths <= SHORT, "middle": (lengths > SHORT) & (lengths < LONG),
             "long": lengths >= LONG}
    by = {k: band_summary([v[mask] for v in samples]) for k,mask in masks.items()}
    counts = {k: sum(w["counts"][k] for w in windows) for k in windows[0]["counts"]}
    eff = {k: sum(w["metrics"][k] for w in windows)/len(windows) for k in ("gpu_util_pct","mfu_pct")}
    pooled = metrics(samples, counts, eff, len(windows)*_spec.scored_ms/1000)
    return dict(traffic=route, batching=policy, seed=seed, windows=windows, metrics=pooled, by_input=by)


def sweep(data, spec, workers, timing_dir, output):
    if workers < 1:
        raise ValueError("workers must be positive")
    if len(ROUTES) != 8 or len(ENGINES) != 10:
        raise ValueError("Expected 8 routing and 10 engine policies")
    metadata = timing_metadata(timing_dir)
    keys = list(product(ROUTES, ENGINES, SEEDS))
    # Each worker keeps only the most recent paired draws. Schedule by seed.
    order = sorted(keys, key=lambda k: k[2])
    with tempfile.TemporaryDirectory() as folder:
        path = compile_kernel(folder)
        args = (path, data, spec, timing_dir)
        if workers == 1:
            init(*args)
            results = {k: trial(k) for k in order}
        else:
            with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"),
                                     initializer=init, initargs=args) as pool:
                results = dict(zip(order, pool.map(trial, order)))
    profile = dict(workload="W2", windows=[d.meta for d in data], source=source_info(spec),
                   config=asdict(CONFIG), rate=1, length_routing=LENGTH_ROUTING,
                   window_ms=spec.window_ms, warmup_ms=spec.warmup_ms, seeds=SEEDS,
                   traffic=ROUTES, batching=ENGINES, reference=mx.REFERENCE, control=mx.CONTROL,
                   **metadata, prefill_chunk=mx.CHUNK, mixed_prefill_decode=False,
                   decode_simulated=False, runs=[results[k] for k in keys])
    output.mkdir(parents=True, exist_ok=True)
    tmp = output / "results.json.tmp"
    tmp.write_text(json.dumps(profile, separators=(',', ':'), allow_nan=False) + '\n', encoding="utf-8")
    tmp.replace(output / "results.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--timing-dir", type=Path, default=DEFAULT_TIMING_DIR)
    args = parser.parse_args()
    spec = Spec.from_args(args)
    data, _ = load(args.trace, spec)
    sweep(data, spec, args.workers, args.timing_dir, args.output)
    print(f"Wrote {len(ROUTES)*len(ENGINES)} combinations × {len(SEEDS)} seeds to {args.output / 'results.json'}")


if __name__ == "__main__":
    main()

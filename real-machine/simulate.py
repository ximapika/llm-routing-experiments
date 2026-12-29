"""Paired CPU replay for live, colocated H20 trials.

Feed the same ordered PageRequests as the live router, including relative
arrival times in ms, request IDs, optional affinity data and chained page IDs.
Run in a separate CPU process with a private working directory. Model fitting
requires the December 2026 H20 calibration archive and pinned Frontier source.
"""
from __future__ import annotations

from dataclasses import asdict
from functools import lru_cache, partial
from math import ceil, isfinite
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from simulator.constants import PAGE
from simulator.frontier.native import NativeTiming
from simulator.frontier_cache import CacheReplay
from simulator.policies.engine import TPS
from simulator.policies.engine.tps import TPSReplay


def load_model(work_dir, *, profiles, source, accelerated=False):
    """Fit once per CPU process. Reuse the returned NativeTiming across trials.

    profiles is the h20-pressure-20261228 folder inside the calibration
    archive's outputs/. Its sibling h20-20261228/raw/profiles must be present.
    source points to the pinned, unmodified Frontier checkout. The optional
    accelerated path uses the pressure study's equivalent scalar evaluation.
    """
    profiles, source = Path(profiles).resolve(), Path(source).resolve()
    work = Path(work_dir).resolve()
    if work.exists() and any(work.iterdir()):
        raise ValueError(f"Use a fresh H20 fit directory: {work}")
    if work.is_relative_to(profiles) or work.is_relative_to(source):
        raise ValueError("Keep the calibration archive and Frontier source read-only")
    if not (profiles / "graph/native_graph.py").is_file():
        raise FileNotFoundError(profiles / "graph/native_graph.py")
    original_path = sys.path[:]
    try:
        sys.path.insert(0, str(profiles / "graph"))
        import native_graph
        import routing

        if native_graph.ROOT != profiles or routing.ROOT != profiles:
            raise RuntimeError("Use one H20 calibration archive per process")
        details = {}
        pred = native_graph.build(source, work, details=details, custom_tp=True)
        pred = routing.apply(pred, details=details)
        details["routed_checks"] = routing.verify(pred, native_graph.stage_for)
        # This is the 94-layer reference path. Only memoize identical shapes.
        predict = lru_cache(maxsize=16384)(partial(native_graph.predict, pred, full_stage=True))
        probes = [(8192, 65536, ()), (57, 128, (5500, 781)),
                  (0, 0, (14650,) * 32), (0, 0, (1234,))]
        details["first_predictions"] = [predict(*shape, False) for shape in probes]
        details["accelerated"] = accelerated
        if accelerated:
            sys.path.insert(0, str(profiles / "native"))
            import fast_routed

            checks = fast_routed.validate(pred, benchmark_steps=0)
            native_graph.sources.dump(work / "consistency.json", checks)
            predict = fast_routed.make_predict(pred)
        native_graph.sources.dump(work / "native_fit.json", details)
        return NativeTiming.from_frontier(pred, gpu="H20", predict=predict)
    finally:
        # The calibration loader imports sibling scripts by bare module name.
        # Keep project code first and retain Frontier only for lazy imports.
        sys.path[:] = original_path + [str(source)]


def summarize(jobs, warmup_ms=0, end_ms=None):
    """Same nearest-rank latencies and token-weighted reuse for either system.

    Jobs have relative ms timestamps. If end_ms is supplied, window throughput
    counts completions in [warmup_ms, end_ms), including pre-window arrivals.
    Otherwise only drained throughput is reported.
    """
    if warmup_ms < 0 or (end_ms is not None and end_ms <= warmup_ms):
        raise ValueError("Invalid measurement window")
    if not jobs or len({j["request_id"] for j in jobs}) != len(jobs):
        raise ValueError("Expected non-empty jobs with unique IDs")
    chosen = []
    for j in jobs:
        if (not 0 <= j["arrival"] < j["first"] <= j["finish"] < float("inf")
                or end_ms is not None and j["arrival"] >= end_ms
                or j["generated"] != j["output_tokens"] or j["generated"] < 1
                or not 0 <= j["reused"] < j["input_tokens"] or j["reused"] % PAGE):
            raise ValueError(f"Incomplete job or invalid timing/cache data: {j['request_id']}")
        if j["arrival"] >= warmup_ms:
            chosen.append(j)
    if not chosen:
        raise ValueError("Expected at least one post-warmup arrival")
    decoded = [j for j in chosen if j["generated"] > 1]
    tokens = sum(j["input_tokens"] for j in chosen)
    cached = sum(j["reused"] for j in chosen)
    last = max(j["finish"] for j in chosen)
    seconds = (max(last, end_ms or 0) - warmup_ms) / 1000
    result = dict(requests=len(chosen), tokens=tokens, cached=cached,
                  tpot_samples=len(decoded), kv_reuse_pct=100 * cached / tokens,
                  drained_rps=len(chosen) / seconds,
                  drained_output_tokens_s=sum(j["generated"] for j in chosen) / seconds)
    if end_ms is not None:
        finished = [j for j in jobs if warmup_ms <= j["finish"] < end_ms]
        window = (end_ms - warmup_ms) / 1000
        result.update(completed_rps=len(finished) / window,
                      output_tokens_s=sum(j["generated"] for j in finished) / window)
    samples = {
        "ttft": [j["first"] - j["arrival"] for j in chosen],
        "tpot": [(j["finish"] - j["first"]) / (j["generated"] - 1) for j in decoded],
        "e2e": [j["finish"] - j["arrival"] for j in chosen],
    }
    for metric, values in samples.items():
        values.sort()
        for p in (50, 90, 95, 99):
            result[f"{metric}_p{p}_ms"] = values[ceil(len(values) * p / 100) - 1] if values else None
    return result


def _job(j):
    return dict(request_id=j.req.request_id, input_tokens=j.req.input_tokens,
                output_tokens=j.req.output_tokens, arrival=j.arrival, service=j.service,
                bucket=j.bucket, engine=j.engine, admitted=j.admitted,
                prefill_start=j.prefill_start, first=j.first, finish=j.finish,
                generated=j.generated, reused=j.reused, ttft_ms=j.first-j.arrival,
                tpot_ms=(j.finish-j.first)/(j.generated-1) if j.generated > 1 else None)


def simulate(cfg, traffic, batching, seed, requests, model, *, warmup_ms=0, end_ms=None):
    """Replay PageRequests from t=0 on a fresh router, cache and native clock.

    All times in jobs and steps use milliseconds relative to the trial origin.
    The input list order resolves simultaneous arrivals. W1's original event
    loop, placements and admission are used with cfg.multi_prefill.
    """
    if not isinstance(model, NativeTiming) or model.gpu != "H20":
        raise TypeError("Expected H20 NativeTiming from load_model()")
    requests = list(requests)
    if not requests or len({r.request_id for r in requests}) != len(requests):
        raise ValueError("Expected non-empty requests with unique IDs")
    for r in requests:
        if (not isfinite(r.arrival_ms) or min(r.input_tokens, r.output_tokens) < 1
                or r.input_tokens + r.output_tokens > 163840
                or len(r.pages) != r.input_tokens // PAGE):
            raise ValueError(f"Invalid request length, arrival or page count: {r.request_id}")
    stop = requests[-1].arrival_ms + 1 if end_ms is None else end_ms
    clock = model.new_clock()
    replay = TPSReplay if batching == TPS else CacheReplay
    sim = replay(cfg, traffic, batching, seed, model=clock)
    engines = {e: (sid, eid) for sid, service in enumerate(sim.services)
               for eid, e in enumerate(service.engines)}
    steps = []

    def observe(engine, now, span, cost, start, end):
        sid, eid = engines[engine]
        wall, device = clock.last_step
        if wall != cost or span not in (0, 1):
            raise RuntimeError("Expected a single matching native step")
        jobs = engine.decoders
        parts = engine.prefill_parts
        q = sum(part[0] for part in parts)
        c = sum(part[1] for part in parts)
        idle = bool(q and not jobs and (engine.last_end is None or now-engine.last_end >= 500))
        steps.append(dict(
            service=sid, engine=eid, start_ms=now, wall_ms=wall, device_ms=device,
            q=q, c=c, idle=idle, contexts=[j.req.input_tokens + j.generated - 1 for j in jobs],
            prefill_id=engine.prefills[0].req.request_id if len(parts) == 1 else None,
            prefill_final=bool(len(parts) == 1 and parts[0][2]), decode_ids=[j.req.request_id for j in jobs]))
        if cfg.multi_prefill:
            steps[-1]["prefills"] = [
                dict(request_id=j.req.request_id, q=query, c=prior, final=done)
                for j, (query, prior, done) in zip(engine.prefills, parts)]

    clock.observe_launch = observe
    jobs = [_job(j) for j in sim.run(requests, 0, stop, warmup_ms, single_step=True)]
    if (len(steps) != clock.counters["frontier_steps"]
            or sum(s["q"] for s in steps) != sum(j["input_tokens"] - j["reused"] for j in jobs)
            or sum(len(s["contexts"]) for s in steps) != sum(r.output_tokens - 1 for r in requests)
            or sum(sum(p["final"] for p in s["prefills"]) if cfg.multi_prefill else s["prefill_final"]
                   for s in steps) != len(jobs)
            or any(e.cache.private or e.cache.reserved or len(e.cache.idle) != len(e.cache.refs)
                   or e.cache.peak > e.cache.capacity for e in engines)):
        raise RuntimeError("Native replay accounting or cache drain failed")
    return dict(config=asdict(cfg), traffic=traffic, batching=batching, seed=seed,
                warmup_ms=warmup_ms, end_ms=end_ms, jobs=jobs, steps=steps,
                metrics=summarize(jobs, warmup_ms, end_ms), timing=dict(clock.counters),
                diagnostics=sim.diagnostics,
                engines=[dict(service=s, engine=i, peak_kv_tokens=e.cache.peak * PAGE,
                              evictions=e.cache.evictions) for e, (s, i) in engines.items()])

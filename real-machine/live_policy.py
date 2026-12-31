"""Router driven by live engine events, using W1 observations by default.

Run in one coordinator event loop. Times are monotonic milliseconds since the
start of a run at the coordinator. Deliver tied completions before arrivals,
and call drain after processing each group of events. No GPU time is predicted.
"""
from __future__ import annotations

from dataclasses import asdict
import math

from simulator.constants import PAGE
from simulator.frontier_cache import CacheEngine, CacheService, PageRequest, private_pages
from simulator.observations import Observations, PrefixTable
from simulator.policies import engine
from simulator.policies.engine import admission
from simulator.policies.engine.tps import (
    FIRST_POLL_MS, MINUTE_MS, NODE_POLL_MS, TPSEngine, TPSService,
)
from simulator.policies.service.routing import observe_prefill
from simulator.simulation import Config, Engine, Job, Replay, uniform


class _ServicePrefixes(PrefixTable):
    """Keep the exact estimates used at lookup, before route publication."""

    def lookup(self, req, now):
        self.hits = super().lookup(req, now)
        return self.hits


class _Dispatch:
    def admit(self, job, index, now):
        super().admit(job, index, now)
        self.dispatch(job)


class _Worker(_Dispatch, CacheEngine):
    pass


class _Service(CacheService):
    engine_class = _Worker


class _TPSWorker(_Dispatch, TPSEngine):
    def __init__(self, cfg, history):
        super().__init__(cfg, history)
        self.last_by_id = {}

    def node_tps(self, now):
        # TPSEngine can assume every decoder advanced on the latest iteration.
        # vLLM can skip a decoder. Preserve the same tick and weighting, using
        # the last *observed* token time for each handler individually.
        if now < FIRST_POLL_MS:
            return None
        tick = int(now) // NODE_POLL_MS * NODE_POLL_MS
        if tick != self.sample_at:
            self.sample_at = tick
            self.sample_count = len(self.decoders)
            self.sample_tps = None
            if self.decoders:
                self.sample_tps = sum(
                    j.generated * 1000 / (self.last_by_id[j.req.request_id] - j.first)
                    for j in self.decoders if j.generated > 1 and self.last_by_id[j.req.request_id] > j.first
                ) / self.sample_count
        return self.sample_tps


class _TPSService(TPSService):
    def __init__(self, cfg, batching, seed):
        super().__init__(cfg, batching, seed)
        self.engines = [_TPSWorker(cfg, self.history) for _ in self.engines]


class Router(Replay):
    """Use the existing policy, observations, queues, limits and paired draws.

    The worker ledger starts at admission, including dispatched jobs waiting
    inside vLLM. Only a real output advances the ledger to decode/completion.
    The page pool mirrors the simulator for routing diagnostics. In E3 neither
    the choice nor the measured reuse comes from this mirror.
    """

    def __init__(self, cfg: Config, traffic: str, batching: str, seed: int,
                 warmup_ms=0, *, start_ms=0):
        self.service_class = _TPSService if batching == engine.TPS else _Service
        super().__init__(cfg, traffic, batching, seed, model=None)
        self.jobs = {}
        self.decisions = {}
        self._outbox = []
        self._known_cache = set()
        self._now = 0.
        for service in self.services:
            for worker in service.engines:
                worker.dispatch = self._dispatch
                worker.seq = 0
                if batching == engine.TPS:
                    worker.minute_offset = start_ms % MINUTE_MS
        self.observations = self._observations(warmup_ms)
        self.diagnostics = self.observations.diagnostics

    def _observations(self, warmup_ms):
        obs = Observations(self, warmup_ms)
        if obs.service_index is not None:
            obs.service_index = _ServicePrefixes(
                len(self.services), self.cfg.policy.prefix_ttl_ms, service=True)
        return obs

    def _dispatch(self, job):
        self.decisions[job.req.request_id].update(engine=job.engine, admitted_ms=job.admitted)
        self._outbox.append((job.service, job.engine, job))

    def _advance(self, now):
        if not math.isfinite(now) or now < self._now:
            raise ValueError(f"non-monotone coordinator time {now}, previous {self._now}")
        self._now = now

    def _pull(self, now):
        for service in self.services:
            service.drain(now)

    def arrive(self, req: PageRequest, now_ms: float) -> Job:
        rid = req.request_id
        if not isinstance(rid, str) or not rid or rid in self.jobs:
            raise ValueError(f"missing or duplicate request id {rid!r}")
        if (any(type(v) is not int or v < 1 for v in (req.input_tokens, req.output_tokens))
                or len(req.pages) != req.input_tokens // PAGE):
            raise ValueError(f"invalid input, output or prefix path for {rid!r}")
        self._advance(now_ms)
        self._pull(now_ms)  # Previously queued work precedes new arrivals.
        obs = self.observations
        draw = uniform(self.seed, req, "service")
        sid, loads = obs.route(req, now_ms, draw)
        job = self.jobs[rid] = Job(req, now_ms, sid)
        selected = self.services[sid]
        queue_sizes = [[len(q) for q in s.queues] for s in self.services]
        selected.enqueue(job, loads, obs)
        if obs.service_index is not None:
            hits = obs.service_index.hits
        elif obs.service_cache:
            hits = [max(w.cache.peek(req) for w in s.engines) / req.input_tokens
                    for s in self.services]
        else:
            hits = [0.] * len(self.services)
        prefills = ([list(row) for row in obs.meter.prefills] if obs.meter else
                    [[len(w.prefills) for w in s.engines] for s in self.services])
        self.decisions[rid] = dict(
            arrival_ms=now_ms, sampled_ms=self.route_state["now_ms"],
            service_prefills=prefills, service_hits=hits,
            service_queues=queue_sizes,
            engine_loads=[asdict(load) for load in loads],
            service=sid, bucket=job.bucket, engine=None, admitted_ms=None,
        )
        selected.drain(now_ms)
        return job

    def drain(self, now_ms: float) -> list[tuple[int, int, Job]]:
        """Return the complete list of new admissions exactly once."""
        self._advance(now_ms)
        self._pull(now_ms)
        result, self._outbox = self._outbox, []
        return result

    def next_wakeup(self, now_ms: float) -> float:
        """Earliest absolute batch or TPS deadline after drain, or infinity."""
        if self.batching == engine.TPS:
            return min(s.next_wakeup(now_ms) for s in self.services)
        return min(admission.next_wakeup(s, now_ms) for s in self.services)

    def _worker(self, sid, eid):
        if (type(sid) is not int or not 0 <= sid < len(self.services)
                or type(eid) is not int or not 0 <= eid < self.cfg.engines_per_service):
            raise ValueError(f"unknown worker ({sid}, {eid})")
        return self.services[sid].engines[eid]

    def snapshot(self, sid: int, eid: int) -> dict:
        e = self._worker(sid, eid)
        s = self.services[sid]
        return dict(running=e.running, tokens=e.tokens, prefilling=len(e.prefills),
                    prefill_tokens=e.prefill_tokens, queued=len(s.queues[eid if s.bucketed else 0]))

    def _check_frame(self, sid, eid, outputs, now, cached, started, finished, seq):
        e = self._worker(sid, eid)
        if seq is not None and (type(seq) is not int or seq != e.seq + 1):
            raise ValueError(f"worker ({sid}, {eid}) expected frame {e.seq+1}, got {seq}")
        ends = set()
        for rid in outputs.keys() | cached.keys() | started.keys():
            job = self.jobs.get(rid)
            if (job is None or job.service != sid or job.engine != eid
                    or job.admitted is None or job.finish is not None):
                raise ValueError(f"unexpected request {rid!r} on ({sid}, {eid})")
            inc = outputs.get(rid, 0)
            if type(inc) is not int or inc < 0 or job.generated + inc > job.req.output_tokens:
                raise ValueError(f"invalid token increment {inc} for {rid!r}")
            if job.generated + inc == job.req.output_tokens:
                ends.add(rid)
            if rid in started:
                t = started[rid]
                if (not math.isfinite(t) or not job.admitted <= t <= now
                        or job.prefill_start is not None and t != job.prefill_start):
                    raise ValueError(f"invalid prefill start {t} for {rid!r}")
            if rid in cached:
                n = cached[rid]
                if (type(n) is not int or not 0 <= n < job.req.input_tokens or n % PAGE
                        or rid in self._known_cache and job.reused != n):
                    raise ValueError(f"invalid cached token count {n} for {rid!r}")
            if inc and rid not in cached and rid not in self._known_cache:
                raise ValueError(f"missing vLLM cached count for {rid!r} at first token")
        if finished is not None:
            ids = tuple(finished)
            if len(ids) != len(ends) or ends != set(ids):
                raise ValueError(f"worker ({sid}, {eid}) completion mismatch, expected {ends}")
        return e

    def step(self, sid: int, eid: int, outputs: dict[str, int], now_ms: float, *,
             cached=None, started=None, finished=None, seq=None) -> list[Job]:
        """Consume an atomic vLLM iteration, returning the jobs that finished.

        outputs contains NEW token counts. Zero is allowed for a chunk with
        no output. Actual cached prompt counts (including zero) must be sent
        by the first token. Optional started times use the coordinator clock.
        Pass finished to check exact fixed output lengths and a gap-free
        per-engine seq starting at one to detect missing or repeated frames.
        """
        cached = {} if cached is None else cached
        started = {} if started is None else started
        e = self._check_frame(sid, eid, outputs, now_ms, cached, started, finished, seq)
        self._advance(now_ms)
        e.seq += 1
        tps = self.batching == engine.TPS
        if tps and now_ms % NODE_POLL_MS:
            e.node_tps(now_ms)
        for rid, n in cached.items():
            self.jobs[rid].reused = n
            self._known_cache.add(rid)
        for rid, t in started.items():
            self.jobs[rid].prefill_start = t

        # Apply the existing decoders first. A batch may include several
        # completing prefills, or decoders that vLLM skipped in this step.
        done = []
        for job in e.decoders:
            n = outputs.get(job.req.request_id, 0)
            job.generated += n
            e.tokens += n
        e.cache.private = sum(private_pages(j) for j in e.decoders)
        e.cache.trim()
        for job in e.decoders:
            if job.generated == job.req.output_tokens:
                job.finish = now_ms
                e.tokens -= job.req.input_tokens + job.generated
                e.cache.release(job.req)
                done.append(job)
        e.decoders = [j for j in e.decoders if j.finish is None]
        e.cache.private = sum(private_pages(j) for j in e.decoders)
        for rid, n in outputs.items():
            job = self.jobs[rid]
            if not n or job.first is not None:
                continue
            if self.traffic == "cache_aware_balanced" and not self.observations.meter:
                observe_prefill(self.route_state, now_ms, job)
            # Publish only completed prompts to the simulator diagnostics.
            # vLLM can finish several, including a non-head prompt, at once.
            e.prefills.remove(job)
            e.prefills.appendleft(job)
            e.cache.reserve(job.req)
            Engine.complete(e, now_ms, 0)
            if n > 1:
                job.generated += n - 1
                e.tokens += n - 1
                if job.generated == job.req.output_tokens:
                    e.decoders.remove(job)
                    job.finish = now_ms
                    e.tokens -= job.req.input_tokens + job.generated
            if job.finish is not None:
                e.cache.release(job.req)
                done.append(job)
            e.cache.private = sum(private_pages(j) for j in e.decoders)
            e.cache.trim()
        if e.reports:
            e.reports.record(now_ms, e)
        if tps:
            for rid, n in outputs.items():
                if n:
                    e.last_by_id[rid] = now_ms
            for job in done:
                e.last_by_id.pop(job.req.request_id)
                key = int(now_ms + e.minute_offset) // MINUTE_MS
                bucket = e.history.setdefault(key, [0, 0.])
                bucket[0] += job.generated
                bucket[1] += now_ms - job.first
        return done

    def assert_drained(self):
        if self._outbox or any(any(s.queues) for s in self.services):
            raise RuntimeError("undispatched or queued work at drain")
        for s in self.services:
            for e in s.engines:
                if (e.running or e.tokens or e.prefill_tokens or e.cache.private
                        or e.cache.reserved or any(e.cache.refs.values())):
                    raise RuntimeError("worker still has active requests or pinned pages")
        for job in self.jobs.values():
            if job.finish is None or job.generated != job.req.output_tokens:
                raise RuntimeError(f"unfinished request {job.req.request_id!r}")

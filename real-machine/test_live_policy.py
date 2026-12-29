"""Pure CPU, deterministic tests of the live router against the W1 replay."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import replace
from itertools import product
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from live_policy import Router
from simulator.frontier_cache import CacheReplay, PageRequest
from simulator.matrix import ROUTES, ENGINES
from simulator.policies import engine
from simulator.policies.base import PolicyConfig
from simulator.policies.engine.tps import TPSReplay
from simulator.simulation import Config


E3 = PolicyConfig(weights=(1., 1.), revised=True, reported=True, estimated=True)


def req(i, at=0, size=512, out=3, root=0):
    return PageRequest(str(i), at, size, out, tuple(range(root, root + size // 16)),
                       user_location=.1, sticky_bucket=123, affinity_bucket=100)


class _Clock:
    """Every simulator launch takes exactly 20 ms, even a mixed step."""

    def __init__(self):
        self.counters = Counter()

    def chunk_ms(self, *args):
        return 20

    def mixed_ms(self, *args):
        return 20, 20

    def decode_span(self, *args):
        return 1, 20


class LivePolicyTest(unittest.TestCase):
    def test_matrix(self):
        """Feed real W1 placement/step traces through the independent live API.

        Comparing every dispatch and admission time checks both levels,
        including stealing, delay, timers, tied arrivals and Balanced history.
        """
        policy = replace(E3, report_ms=100, report_delay_ms=10, length_split=400,
                         prefill_limit=2, prefill_token_limit=900, prefix_ttl_ms=500)
        cfg = Config(policy=policy, engines_per_service=2, request_limit=3, token_limit=1400)
        times = [0]*12 + [10]*5 + [20, 40, 80, 99, 100, 110, 140, 150, 350,
                              999, 1000, 1001, 1150, 61000, 61020, 61040, 61101]
        requests = [replace(req(i, at, (257, 384, 768, 512)[i % 4], 1+i%5, i%3*1000),
                            user_location=(i % 7) / 7, affinity_bucket=i % 11,
                            sticky_bucket=(i*333) % 1000)
                    for i, at in enumerate(times)]
        for traffic, batching in product(ROUTES, ENGINES):
            with self.subTest(traffic=traffic, batching=batching):
                cls = TPSReplay if batching == engine.TPS else CacheReplay
                ref = cls(cfg, traffic, batching, 7, model=_Clock())
                expected = ref.run(requests, 0, 70000, single_step=True)
                router = Router(cfg, traffic, batching, 7)
                events = defaultdict(lambda: defaultdict(dict))
                arrivals = defaultdict(list)
                for j in expected:
                    arrivals[j.arrival].append(j.req)
                    for n in range(j.req.output_tokens):
                        events[j.first + n*20][j.service, j.engine][j.req.request_id] = n
                sent = {}
                for t in sorted(set(events) | set(arrivals)):
                    while router.next_wakeup(router._now) < t:
                        tick = router.next_wakeup(router._now)
                        for sid, eid, j in router.drain(tick):
                            self.assertNotIn(j.req.request_id, sent)
                            sent[j.req.request_id] = (sid, eid, tick)
                    for (sid, eid), outputs in sorted(events[t].items()):
                        for rid in outputs:
                            self.assertEqual(sent[rid][:2], (sid, eid))
                        first = {rid: expected[int(rid)] for rid, n in outputs.items() if n == 0}
                        router.step(sid, eid, {rid: 1 for rid in outputs}, t,
                                    cached={rid: j.reused for rid, j in first.items()},
                                    started={rid: j.prefill_start for rid, j in first.items()},
                                    finished={rid for rid in outputs if expected[int(rid)].finish == t})
                    for row in arrivals[t]:
                        router.arrive(row, t)
                    for sid, eid, j in router.drain(t):
                        self.assertNotIn(j.req.request_id, sent)
                        sent[j.req.request_id] = (sid, eid, t)
                router.assert_drained()
                self.assertEqual(expected, list(router.jobs.values()))
                self.assertEqual(ref.diagnostics, router.diagnostics)
                self.assertEqual(sent, {j.req.request_id: (j.service, j.engine, j.admitted)
                                        for j in expected})

    def test_concurrent_and_partial(self):
        router = Router(Config(policy=E3, engines_per_service=1), "user_weighted", engine.CACHE, 7)
        for i in range(3):
            router.arrive(req(i, out=i+1), 0)
        self.assertEqual(len(router.drain(0)), 3)
        router.step(0, 0, {"2": 0}, 1, started={"2": .5}, cached={"2": 0}, seq=1)
        self.assertEqual(router.snapshot(0, 0), dict(running=3, tokens=1536, prefilling=3,
                                                     prefill_tokens=1536, queued=0))
        router.step(0, 0, {"2": 1, "0": 1}, 2, cached={"0": 0}, finished=["0"], seq=2)
        self.assertEqual(router.snapshot(0, 0), dict(running=2, tokens=1025, prefilling=1,
                                                     prefill_tokens=512, queued=0))
        router.step(0, 0, {"1": 1}, 3, cached={"1": 496}, seq=3)
        self.assertEqual(router.jobs["2"].generated, 1)
        router.step(0, 0, {"1": 1, "2": 1}, 4, finished=["1"], seq=4)
        self.assertEqual(router.snapshot(0, 0)["tokens"], 514)
        router.step(0, 0, {"2": 1}, 5, finished=["2"], seq=5)
        self.assertEqual(router.jobs["2"].prefill_start, .5)
        router.assert_drained()

    def test_each_layer_observes_its_own_clock(self):
        p = replace(E3, report_ms=1000, report_delay_ms=30, prefix_ttl_ms=4000)
        router = Router(Config(policy=p, engines_per_service=1), "cache_aware_balanced",
                        engine.CACHE, 7)
        j = router.arrive(req(0), 0)
        s = j.service
        router.drain(0)
        for i, t in [(1, 1), (2, 31), (3, 1030)]:
            router.arrive(req(i, t), t)
            router.drain(t)
        a, b, c = (router.decisions[str(i)] for i in (1, 2, 3))
        self.assertEqual(a["service_hits"][s], 1)
        self.assertEqual(a["service_prefills"][s], [0])
        self.assertEqual(a["engine_loads"][0]["hit"], 1)
        self.assertEqual(a["engine_loads"][0]["running"], 0)
        self.assertEqual(b["engine_loads"][0]["running"], 2)
        self.assertEqual(b["service_prefills"][s], [0])
        self.assertEqual(c["service_prefills"][s], [3])
        router.step(s, 0, {"0": 1}, 1040, cached={"0": 128})
        router.arrive(req(4, 2029), 2029)
        self.assertEqual(router.route_state["uncached"], {})
        router.arrive(req(5, 2030), 2030)
        self.assertEqual(router.route_state["uncached"], {0: {s: 384}})
        router.arrive(req(6, 6030), 6030)
        self.assertEqual(router.decisions["6"]["service_hits"], [0., 0.])
        self.assertEqual(router.decisions["6"]["engine_loads"][0]["hit"], 0.)

    def test_invalid_frames_are_rejected_before_mutation(self):
        router = Router(Config(policy=E3, engines_per_service=1), "user_weighted", engine.CACHE, 7)
        router.arrive(req(0), 0)
        router.drain(0)
        original = router.snapshot(0, 0)
        for fields in (dict(seq=2), dict(finished=["0"]), dict(cached={"0": 5}),
                       dict(cached={"0": 512}), dict(started={"0": 20}), dict(cached={}),
                       dict(outputs={"0": 1, "bad": 1}), dict(outputs={"0": 4})):
            data = dict(outputs={"0": 1}, cached={"0": 0}, seq=1)
            data.update(fields)
            with self.assertRaises(ValueError):
                router.step(0, 0, now_ms=10, **data)
            self.assertEqual(original, router.snapshot(0, 0))
        router.step(0, 0, {"0": 1}, 10, cached={"0": 0}, seq=1)
        for sid, seq, t in [(1, 1, 11), (0, 1, 11), (0, 2, 9)]:
            with self.assertRaises(ValueError):
                router.step(sid, 0, {"0": 1}, t, seq=seq)
        router.step(0, 0, {"0": 2}, 12, finished=["0"], seq=2)
        router.assert_drained()


if __name__ == "__main__":
    unittest.main()

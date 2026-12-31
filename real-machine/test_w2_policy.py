"""Replay native W2 completions through the live router. No GPU or logs needed."""
from collections import defaultdict
from dataclasses import replace
from itertools import product
import math
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from cases import config
from simulator.frontier.native import NativeTiming
from simulator.policies import engine
from w2 import run
from w2.workload import Spec, prepare
from w2_input import W2Request, install_draws, _pages
from w2_policy import Length263648Router, Router, _Prefixes
from worker import serve
from vllm_steps import Engine


CFG = replace(config(6, 2), token_limit=322816, cache_tokens=1750656, multi_prefill=True)


def drive(router, rows, reference):
    """Feed only observed completion times, assignments and reuse from the kernel."""
    frames = defaultdict(lambda: defaultdict(dict))
    for r, j in zip(rows, reference, strict=True):
        frames[float(j["first"])][int(j["service"]), int(j["engine"])][r.request_id] = int(j["reused"])
    arrivals = defaultdict(list)
    for r in rows:
        arrivals[r.arrival_ms].append(r)
    for now in sorted(frames.keys() | arrivals.keys()):
        while (wake := router.next_wakeup(router._now)) < now:
            router.drain(wake)
        for lane, cached in frames[now].items():
            router.step(*lane, dict.fromkeys(cached, 1), now, cached=cached, finished=cached)
        router.drain(now)
        for req in arrivals[now]:
            router.arrive(req, now)
            router.drain(now)
    router.assert_drained()


class LiveW2Test(unittest.TestCase):
    def test_service_length_range_is_opt_in(self):
        prompt = W2Request("r", 0, 25 * 1024, 1, range(25 * 64))
        args = (CFG, "length_aware", engine.CACHE, 17)
        original = Router(*args)
        revised = Length263648Router(*args)
        self.assertEqual(revised.observations.route(prompt, 0., .999)[0], 0)
        self.assertNotEqual(original.observations.route(prompt, 0., .999)[0], 0)
        self.assertEqual(revised.cfg.policy.length_split, 24 * 1024)

    def test_prefix_geometry_and_ttl(self):
        r = W2Request("r", 0, 1600, 1, range(100))
        for service, expected in ((True, [256, 512, 768, 1024, 1536]),
                                  (False, [256, 512, 1024])):
            table = _Prefixes(2, 100, service=service)
            self.assertEqual([k[0] for k in table.keys(r)], expected)
            table.publish(r, 0, 1)
            self.assertEqual(table.lookup(r, 99), [0., expected[-1]/1600])
            self.assertEqual(table.lookup(r, 199), [0., 0.])

    def test_one_token_required(self):
        router = Router(CFG, "length_aware", engine.DYNAMIC, 17)
        with self.assertRaisesRegex(ValueError, "one output token"):
            router.arrive(W2Request("r", 0, 512, 2, range(32)), 0)
        worker = Mock(active=0)
        worker.snapshot.return_value = {}
        msgs = [dict(kind="reset", run="w2", epoch=0), dict(kind="add", run="w2", output=2)]
        with patch("worker.receive", side_effect=msgs), patch("worker.send"):
            with self.assertRaisesRegex(ValueError, "one output token"):
                serve(worker, Mock(), Mock(), prefill_only=True)
        worker.add.assert_not_called()

    def test_prefill_probe(self):
        class FakeEngine:
            active = 0
            lengths = []
            def add(self, key, prompt, n):
                self.lengths.append(n)
                self.active, self.key = 1, key
            def step(self):
                self.active = 0
                hit = {"cold": 0, "repeat": 8192, "shared": 1024, "host": 8192}
                return dict(cached={self.key:hit[self.key]}, emitted={self.key:1},
                            decode_ids=[], external={"host":8192} if self.key=="host" else {})
            def reset(self):
                assert not self.active
        worker = FakeEngine()
        self.assertEqual(Engine.probe(worker, prefill_only=True)["output_tokens"], 4)
        self.assertEqual(worker.lengths, [1, 1, 1, 1])

    @unittest.skipUnless(shutil.which("c++"), "requires C++17")
    def test_all_36_match_native_w2(self):
        # Burst arrivals exercise steals, Batch's timer, report boundaries,
        # and the service-0-only preference for short prompts.
        spec = Spec(0, 40000, 500, 41)
        raw = []
        for t in (0, 50, 100, 995, 1000, 1001, 5000, 10000, 31000):
            for n in (512, 400, 900, 12300, 24576, 32768, 60000, 800, 2400, 101):
                i = len(raw)
                prefix = min(i % 6 + 1, n//256)
                blocks = (i % 3,) * prefix + (i+10,) * (n//256 - prefix)
                raw.append((str(i), t, n, blocks))
        data = prepare(raw, spec, 0)
        # Anonymized ids differ from the ids used to draw these numbers.
        inputs = run.pack(data, 17)
        pages, offsets = _pages(data.lengths, data.indexes, data.paths)
        rows = [W2Request(f"0-{i}", t, n, 1, pages[offsets[i]:offsets[i+1]],
                          seed=17, draws=tuple(float(inputs[k][i]) for k in
                                                ("tie", "service_draw", "bucket_draw")))
                for i, (_, t, n, _) in enumerate(raw)]
        clock = NativeTiming(lambda *a: (12., 9.), gpu="A100", predict_batch=lambda *a: (25., 20.))
        _, grid = run._grid(clock)
        with TemporaryDirectory() as tmp, patch("live_policy.uniform"), patch("simulator.simulation.uniform"):
            install_draws(rows)
            lib = run.open_kernel(run.compile_kernel(tmp))
            cases = [(route, policy, Router, {}) for route, policy in
                     product(run.ROUTES[:6], run.ENGINES[:6])]
            cases.append(("length_aware", engine.CACHE, Length263648Router,
                          dict(long_min=26624, split=36864, short_max=49152)))
            for route, policy, router, ranges in cases:
                with self.subTest(route=route, policy=policy, ranges=ranges), patch.dict(run.LENGTH_ROUTING, ranges):
                    out, stats = run.replay(lib, grid, data, inputs, route, policy, spec, CFG)
                    live = router(CFG, route, policy, 17, warmup_ms=spec.warmup_ms)
                    drive(live, rows, out)
                    for j, r in zip(live.jobs.values(), out, strict=True):
                        bucket = -1 if j.bucket is None else j.bucket
                        self.assertEqual((j.service, bucket, j.engine, j.admitted, j.first),
                                         tuple(r[k] for k in ("service","bucket","engine","admitted","first")))
                    self.assertEqual(live.next_wakeup(live._now), math.inf)
                    self.assertEqual(live.diagnostics["load_n"], stats.load_n)
                    self.assertAlmostEqual(live.diagnostics["load_ae"], stats.load_ae)

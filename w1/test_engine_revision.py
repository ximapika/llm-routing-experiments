"""Small policy comparisons independent of the runtime and timing tables."""
from dataclasses import replace
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

from simulator.frontier_cache import PageRequest
from simulator.policies.base import Load, PolicyConfig
from simulator.policies.engine import BATCH, CACHE, DYNAMIC, ISOLATED, LENGTH, MULTI, STICKY, TPS
from simulator.policies.engine.selection import choose_bucket
from simulator.policies.engine.tps import TPSService
from simulator.simulation import Config, Job, Service


def request(i, tokens=32, at=0):
    return PageRequest(str(i), at, tokens, 4, (), sticky_bucket=999)


EMPTY = Load(0, 0, 0, 0, 0, 0)
REVISED = PolicyConfig(revised=True)


class EngineRevisionTests(unittest.TestCase):
    def test_cache_counts_queue_in_both_stages(self):
        for policy in (CACHE, MULTI):
            busy = replace(EMPTY, queued=4, hit=1.)
            self.assertEqual(choose_bucket(policy, request(0), [busy, EMPTY], REVISED, .1, {}), 1)
            self.assertEqual(choose_bucket(policy, request(0), [busy, EMPTY], PolicyConfig(), .1, {}), 0)
            waiting = replace(EMPTY, queued=2)
            self.assertEqual(choose_bucket(policy, request(0), [waiting, EMPTY], REVISED, .3, {}), 1)
            # Both above capacity. Smallest combined queue+prefill count survives.
            full = replace(EMPTY, queued=3, prefilling=2, hit=1.)
            self.assertEqual(choose_bucket(policy, request(0), [full, busy], REVISED, .1, {}), 1)

    def test_length_window_and_directional_steal(self):
        cfg = replace(REVISED, extension_e=0, extension_f=0)
        self.assertEqual(choose_bucket(LENGTH, request(0, 200000), [EMPTY] * 4, cfg, 0., {}), 3)
        service = Service(Config(policy=replace(cfg, prefill_limit=1)), LENGTH, 7)
        for i in (0, 1, 2):
            service.engines[i].prefills.append(Job(request(i), 0, 0))
        job = Job(request(4), 0, 0)
        service.queues[0].append(job)
        service.drain(0)
        self.assertIsNone(job.admitted)
        service.engines[0].prefills.clear()
        service.drain(1)
        self.assertEqual(job.engine, 0)

    def test_batch_unlocked_after_first(self):
        for revised in (False, True):
            service = Service(Config(policy=PolicyConfig(revised=revised)), BATCH, 7)
            first, second = Job(request(0), 0, 0), Job(request(1), 105, 0)
            service.queues[0].append(first)
            service.drain(0)
            self.assertIsNone(first.admitted)
            service.drain(100)
            self.assertEqual(first.admitted, 100)
            service.queues[0].append(second)
            service.drain(105)
            self.assertEqual(second.admitted, 105 if revised else None)

    def test_sorted_dynamic_skips_oversized_head(self):
        service = Service(Config(policy=replace(REVISED, dynamic_sorted=True), engines_per_service=1,
                                 token_limit=100), DYNAMIC, 7)
        engine = service.engines[0]
        engine.tokens = 90
        engine.decoders.append(Job(request(0), 0, 0))
        first, second = Job(request(1, 20), 0, 0), Job(request(2, 10), 0, 0)
        service.queues[0].extend([first, second])
        service.drain(0)
        self.assertEqual(list(service.queues[0]), [first])
        self.assertEqual(second.admitted, 0)

    def test_isolated_share_and_cooldown(self):
        state = {"long_share": .4}
        loads = [replace(EMPTY, queued=2)] + [EMPTY] * 3
        self.assertEqual(choose_bucket(ISOLATED, request(0, 50000), loads, REVISED, 0, state), 1)
        self.assertTrue(state["reshard"])
        choose_bucket(ISOLATED, request(1, 50000, 29_999), loads, REVISED, 0, state)
        self.assertEqual(state["long_share"], .5)

    def test_sticky_queue_limit(self):
        service = Service(Config(policy=replace(REVISED, prefill_limit=1)), STICKY, 7)
        service.engines[1].prefills.append(Job(request(0), 0, 0))
        service.queues[1].extend(Job(request(i), 0, 0) for i in range(1, 10))
        service.drain(0)
        self.assertEqual(len(service.queues[1]), 9)
        service.queues[1].append(Job(request(10), 0, 0))
        service.drain(1)
        self.assertEqual(len(service.queues[1]), 9)
        self.assertEqual(service.engines[0].running, 1)

    def test_tps_delay_precedes_fetch_and_is_shared(self):
        service = TPSService(Config(policy=REVISED, engines_per_service=2), TPS, 7)
        service.history[0] = [100, 1000]
        engine = service.engines[0]
        engine.decoders.append(Job(request(1), 0, 0, first=60_000, generated=2))
        engine.last_emit = 60_100
        service.drain(61_000)
        self.assertEqual(service.next_wakeup(61_000), 61_200)
        service.queues[0].extend(Job(request(i), 61_190, 0) for i in (2, 3))
        service.drain(61_190)
        self.assertEqual(len(service.queues[0]), 2)
        service.drain(61_200)
        self.assertEqual(len(service.queues[0]), 1)
        self.assertEqual(service.next_wakeup(61_200), 61_400)

    @unittest.skipUnless(shutil.which("c++"), "requires C++17")
    def test_single_output_token_agrees_with_prefill_kernel(self):
        """Match all shared policies, with no decode or reusable input pages."""
        import numpy as np
        from simulator.frontier.time import FrontierTime
        from simulator.frontier_cache import CacheReplay
        from simulator.matrix import PREFILL_ENGINES
        from simulator.policies.engine.tps import TPSReplay
        from tools.demo import write_timing
        from w2 import run
        from w2.workload import prepare, Spec

        spec = Spec(0, 220_000, 0, 1)
        # Simultaneous bursts build a queue. The gaps allow another isolation adjustment.
        rows = [(str(i), i // 40 * 31_000, 35 + i * 31 % 213, ()) for i in range(240)]
        data = prepare(rows, spec, 0)
        inputs = run.pack(data, 7)
        requests = [PageRequest(k, t, n, 1, tuple(range(i * 16, i * 16 + n // 16)))
                    for i, (k, t, n, _) in enumerate(rows)]
        with TemporaryDirectory() as folder:
            path = Path(folder)
            write_timing(path)
            lib = run.open_kernel(run.compile_kernel(path))
            model, grid = run._grid(path)
            for revised in (False, True):
                p = PolicyConfig(weights=(1., 1.), prefill_limit=1, revised=revised)
                if revised:
                    p = replace(p, dynamic_sorted=True, extension_e=0., extension_f=0.,
                                length_split=128, top_k_buckets=2, reported=True, report_delay_ms=10.)
                config = Config(policy=p, engines_per_service=4)
                for policy in PREFILL_ENGINES:
                    with self.subTest(revised=revised, policy=policy):
                        cls = TPSReplay if policy == TPS else CacheReplay
                        replay = cls(config, "weighted", policy, 7, model=FrontierTime(path))
                        jobs = replay.run(requests, 0, spec.window_ms)
                        native, _ = run.replay(lib, grid, data, inputs, "weighted", policy, spec, config)
                        for key in ("service", "bucket", "engine", "admitted", "first"):
                            values = [getattr(j, key) for j in jobs]
                            expected = [-1 if v is None else v for v in values]
                            np.testing.assert_allclose(native[key], expected, rtol=0, atol=1e-8)

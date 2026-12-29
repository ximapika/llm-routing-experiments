"""Small physical prefill steps with deterministic clock and no model files."""
from array import array
import shutil
import unittest

from simulator.constants import CHUNK, PAGE
from simulator.efficiency import ATTN, LINEAR, LOGITS, Meter, prefill_flops
from simulator.frontier.native import NativeTiming
from simulator.frontier_cache import CacheEngine, CacheReplay, PagePool, PageRequest
from simulator.page_pool import MatrixPool
from simulator.policies.engine import FIXED
from simulator.policies.engine.tps import TPSEngine
from simulator.simulation import Config, Job


def request(name, length, output=1, first_id=1):
    pages = array("I", range(first_id, first_id + length // PAGE))
    return PageRequest(name, 0, length, output, pages)


def admit(engine, req, at=0):
    job = Job(req, at, 0)
    engine.admit(job, 0, at)
    return job


def clock(calls):
    def batch(prefills, contexts, idle):
        calls.append((prefills, contexts, idle))
        return 10., 8.

    def scalar(q, c, contexts, idle):
        return batch(((q, c),) if q else (), contexts, idle)

    return NativeTiming(scalar, predict_batch=batch).new_clock()


class PrefillTests(unittest.TestCase):
    def test_tight_pool_defers_new_suffix_until_decode_finishes(self):
        for pool in ([PagePool, MatrixPool] if shutil.which("c++") else [PagePool]):
            with self.subTest(pool=pool):
                engine = CacheEngine(Config(multi_prefill=True))
                engine.cache = pool(3*PAGE)
                a = admit(engine, request("a", 32, output=2))
                b = admit(engine, request("b", 32, first_id=3))
                model = clock([])
                engine.complete(10, engine.launch(0, model, 100, False)[0])
                self.assertEqual((a.first, b.prefill_start), (10, None))
                engine.complete(20, engine.launch(10, model, 100, False)[0])
                self.assertEqual((a.finish, b.prefill_start), (20, None))
                engine.complete(30, engine.launch(20, model, 100, False)[0])
                self.assertEqual((b.first, engine.running, engine.cache.reserved), (30, 0, 0))

    def test_cache_pins_and_reservations(self):
        for pool_type in ([PagePool, MatrixPool] if shutil.which("c++") else [PagePool]):
            with self.subTest(pool=pool_type):
                pool = pool_type(5 * PAGE)
                first, second = request("a", 32), request("b", 33)
                pool.reserve(first)
                pool.reserve(second)
                self.assertEqual((pool.peek(second), pool.reserved), (0, 3))
                pool.publish(first)
                pool.release(first)
                # A partial follower holds its private reservation and pins
                # already-published shared keys, even after its peer exits.
                self.assertEqual((pool.peek(second), pool.reserved, len(pool.idle)), (32, 1, 0))
                pool.publish(second)
                pool.release(second)
                self.assertEqual((pool.reserved, len(pool.idle), len(pool.refs)), (0, 2, 2))
                third = request("c", 64, first_id=11)
                pool.reserve(third)
                pool.publish(third)
                pool.release(third)
                self.assertEqual((pool.evictions, pool.peek(second), pool.peak), (1, 16, 5))

    def test_serial_default_and_parallel_visibility(self):
        for multi in (False, True):
            calls = []
            model = clock(calls)
            engine = CacheEngine(Config(multi_prefill=True) if multi else Config())
            a, b = [admit(engine, request(name, 33)) for name in ("a", "b")]
            steps, t = engine.launch(0, model, 100, False)
            self.assertEqual((steps, t), (0, 10.))
            self.assertEqual(engine.cache.peek(a.req), 0)
            c = admit(engine, request("c", 33), at=1)
            engine.complete(10, 0)
            self.assertEqual(a.first, 10)
            self.assertEqual(b.first, 10 if multi else None)
            self.assertIsNone(c.prefill_start)
            while engine.running:
                steps, cost = engine.launch(t, model, 100, False)
                t += cost
                engine.complete(t, steps)
            self.assertEqual((a.reused, b.reused, c.reused), (0, 32, 32))
            self.assertEqual(len(calls), 2 if multi else 3)
            queries = ((33, 0), (1, 32)) if multi else ((33, 0),)
            self.assertEqual(calls[0], (queries, (), True))
            self.assertEqual(model.counters["prefill_steps"], 2 if multi else 0)
            if not multi:
                self.assertNotIn("multi_prefill_steps", model.counters)
            self.assertEqual((engine.tokens, engine.prefill_tokens), (0, 0))

    def test_same_step_prefixes_and_visibility(self):
        # verify02 burst shapes, including a predecessor's final chunk.
        for pool_type in ([PagePool, MatrixPool] if shutil.which("c++") else [PagePool]):
            for n, m, common in [(808, 816, 768), (8192+9, 8192+7, 8192)]:
                with self.subTest(pool=pool_type, common=common):
                    model = clock([])
                    engine = CacheEngine(Config(multi_prefill=True))
                    engine.cache = pool_type((n + m - common + 2 * PAGE) // PAGE * PAGE)
                    a = admit(engine, request("a", n))
                    b = admit(engine, request("b", m))
                    for i in range(common // PAGE, len(b.req.pages)):
                        b.req.pages[i] += 1000
                    engine.launch(0, model, 100, False)
                    if n > CHUNK:
                        engine.complete(10, 0)
                        self.assertIsNone(b.prefill_start)
                        self.assertEqual(engine.cache.peek(b.req), 0)
                        engine.launch(10, model, 100, False)
                    self.assertEqual((a.reused, b.reused), (0, common))
                    self.assertEqual(engine.cache.peek(b.req), 0)
                    self.assertEqual(model.counters["same_step_hits"], 1)
                    self.assertEqual(model.counters["same_step_reused_tokens"], common)
                    self.assertEqual(model.counters["new_tokens"], n+m-common)
                    engine.complete(b.prefill_start+10, 0)
                    self.assertEqual(a.first, b.first)
                    self.assertEqual(len(engine.cache.refs), len(engine.cache.idle))

    def test_partial_continuation_mixed_with_decode(self):
        calls = []
        model = clock(calls)
        meter = Meter(model)
        engine = CacheEngine(Config(multi_prefill=True))
        a = admit(engine, request("first", 16, output=2, first_id=700))
        engine.launch(0, model, 100, False)
        engine.complete(10, 0)
        b = admit(engine, request("second", 32, output=2), 10)
        c = admit(engine, request("third", CHUNK), 10)
        d = admit(engine, request("fourth", 33), 10)
        steps, cost = engine.launch(10, model, 100, False)
        self.assertEqual(calls[-1], (((32, 0), (CHUNK-33, 32)), (16,), False))
        self.assertEqual(engine.finishing_prefills, (b,))
        meter(engine, 10, steps, cost, 0, 100)
        work = prefill_flops(32, 0, True) + prefill_flops(CHUNK-33, 32, False)
        self.assertEqual(meter.flops, work + LINEAR + LOGITS + ATTN*17)
        self.assertEqual(meter.device_ms, 8)
        engine.complete(20, steps)
        self.assertEqual((a.finish, b.first, b.generated), (20, 20, 1))
        self.assertEqual((c.prefill_start, c.first, d.prefill_start), (10, None, None))
        self.assertEqual(engine.processed, CHUNK-1)
        engine.launch(20, model, 100, False)
        self.assertEqual(calls[-1], (((1, CHUNK-1), (1, 32)), (32,), False))
        engine.complete(30, 0)
        self.assertEqual((b.finish, c.first, d.first), (30, 30, 30))
        self.assertEqual((engine.tokens, engine.prefill_tokens, engine.running), (0, 0, 0))
        self.assertEqual((engine.cache.reserved, engine.cache.private), (0, 0))
        self.assertEqual(len(engine.cache.idle), len(engine.cache.refs))
        counters = model.counters
        self.assertEqual((counters["prefill_calls"], counters["prefill_chunks"]), (4, 5))
        self.assertEqual((counters["prefill_steps"], counters["multi_prefill_steps"]), (3, 2))
        self.assertEqual((counters["mixed_steps"], counters["decode_tokens"]), (2, 2))
        self.assertEqual(counters["new_tokens"], CHUNK + 17)
        self.assertEqual(counters["frontier_steps"], 3)

    def test_sequence_cap_and_tps(self):
        calls = []
        model = clock(calls)
        engine = TPSEngine(Config(multi_prefill=True, request_limit=32))
        jobs = [admit(engine, request(str(i), 5)) for i in range(33)]
        engine.launch(0, model, 100, False)
        self.assertEqual(len(calls[-1][0]), 32)
        engine.complete(10, 0)
        self.assertIsNone(jobs[-1].first)
        self.assertEqual(engine.history[0], [32, 0.0])
        engine.launch(10, model, 100, False)
        engine.complete(20, 0)
        self.assertEqual(engine.history[0], [33, 0.0])

    def test_balanced_counts_every_completed_prompt(self):
        model = clock([])
        cfg = Config(multi_prefill=True, engines_per_service=1)
        sim = CacheReplay(cfg, "cache_aware_balanced", FIXED, 7, model=model)
        rows = [request(str(i), 13) for i in range(5)]
        jobs = sim.run(rows, 0, 1000)
        self.assertGreater(model.counters["multi_prefill_steps"], 0)
        self.assertEqual(sum(sim.route_state["uncached"][0].values()), sum(j.req.input_tokens for j in jobs))

"""FIFO step boundaries, joint timing and KV visibility in the W2 kernel."""
from tempfile import TemporaryDirectory
import unittest

from simulator.efficiency import prefill_flops
from simulator.frontier.native import NativeTiming
from simulator.frontier_cache import CacheReplay, PageRequest
from simulator.policies.base import PolicyConfig
from simulator.simulation import Config
from . import run
from .workload import Spec, prepare


class MultiPrefillTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.lib = run.open_kernel(run.compile_kernel(folder.name))

    def replay(self, requests, *, spec=Spec(0, 5000, 0, 1), multi=True, batch=True,
               cache=500_000, limit=32, prefill_limit=4, draws=None):
        self.steps = []

        def predict(prefills, contexts, idle):
            self.assertEqual(contexts, ())
            self.steps.append((prefills, idle))
            return 10., 8.

        def single(q, c, contexts, idle):
            return predict(((q, c),), contexts, idle)

        clock, grid = run._grid(NativeTiming(single, gpu="A100", predict_batch=predict if batch else None))
        rows = [(str(j), at, length, (family,) * (length // 256))
                for j, (at, length, family) in enumerate(requests)]
        data = prepare(rows, spec, 0)
        inputs = run.pack(data, 17)
        inputs["service_draw"] = 0 if draws is None else draws
        policy = PolicyConfig(weights=(1., 1.), prefill_limit=prefill_limit)
        cfg = Config(engines_per_service=1, cache_tokens=cache, policy=policy,
                     request_limit=limit, multi_prefill=multi)
        route, engine = run.mx.REFERENCE
        if draws is not None:
            route = "cache_aware_pure"
        jobs, stats = run.replay(self.lib, grid, data, inputs, route, engine, spec, cfg)
        self.assertEqual(clock.counters["frontier_steps"], stats.prefill_steps)
        self.assertEqual(len(self.steps), stats.prefill_steps)
        return jobs, stats

    def test_arrivals_join_tail_then_fill_next_partial(self):
        jobs, stats = self.replay([(0, 9000, 1), (5, 128, 2), (9, 8192, 3), (11, 16, 4)])
        self.assertEqual(self.steps, [(((8192, 0),), True),
                                     (((808, 8192), (128, 0), (7256, 0)), False),
                                     (((936, 7256), (16, 0)), False)])
        self.assertEqual(jobs["prefill_start"].tolist(), [0, 10, 10, 20])
        self.assertEqual(jobs["first"].tolist(), [20, 20, 30, 30])
        self.assertEqual((stats.prefill_chunks, stats.prefill_steps, stats.multi_prefill_steps,
                          stats.max_prefill_batch), (6, 3, 2, 3))
        self.assertEqual((stats.busy, stats.device), (30, 24))
        self.assertEqual(stats.flops, sum(prefill_flops(n, 0, True) for n in (9000, 128, 8192, 16)))

    def test_step_local_prefix_shares_full_blocks_and_charges_once(self):
        jobs, stats = self.replay([(0, 808, 1), (0, 816, 1)], cache=864)
        self.assertEqual(jobs["reused"].tolist(), [0, 768])
        self.assertEqual(jobs["first"].tolist(), [10, 10])
        self.assertEqual((stats.peak_pinned_tokens, stats.peak_tokens), (864, 864))
        self.assertEqual(stats.prefill_tokens, 856)
        self.assertEqual((stats.same_step_hits, stats.same_step_reused_tokens), (1, 768))

    def test_tail_exposes_entire_prefix_and_hit_ceiling(self):
        jobs, stats = self.replay([(0, 8193, 1), (5, 8193, 1), (5, 8192, 1), (20, 8193, 1)])
        self.assertEqual(jobs["reused"].tolist(), [0, 8192, 7936, 8192])
        self.assertEqual(jobs["first"].tolist(), [20, 20, 20, 30])
        self.assertEqual((stats.same_step_hits, stats.same_step_reused_tokens), (2, 16128))

    def test_routing_sees_only_completed_steps(self):
        # The same draw sends a cold request to service 1. Service 0 becomes
        # preferable only at the first step's completion, before step 2 ends.
        requests = [(0, 808, 1), (0, 816, 1), (5, 816, 1), (10, 816, 1)]
        jobs, stats = self.replay(requests, draws=[0, 0, .75, .75])
        self.assertEqual(jobs["service"].tolist(), [0, 0, 1, 0])
        self.assertEqual(jobs["reused"].tolist(), [0, 768, 0, 768])
        self.assertEqual(stats.same_step_hits, 1)

    def test_partial_continues_with_original_prefix(self):
        jobs, stats = self.replay([(0, 512, 1), (0, 8704, 1), (5, 513, 1)])
        self.assertEqual(jobs["reused"].tolist(), [0, 512, 512])
        self.assertEqual(self.steps[1], (((512, 8192), (1, 512)), False))
        self.assertEqual(stats.peak_pinned_tokens, 8704 + 16)
        self.assertEqual((stats.same_step_hits, stats.same_step_reused_tokens), (1, 512))

    def test_kv_pressure_defers_suffix_and_evicts_inactive(self):
        jobs, stats = self.replay([(0, 768, 1), (0, 512, 2), (0, 512, 3)], cache=1024)
        self.assertEqual(jobs["prefill_start"].tolist(), [0, 10, 10])
        self.assertEqual(jobs["reused"].tolist(), [0, 0, 0])
        self.assertEqual((stats.evicted_blocks, stats.peak_pinned_tokens), (3, 1024))

    def test_serial_fallback_and_no_implicit_batch_approximation(self):
        requests = [(0, 512, 1), (0, 512, 1)]
        with self.assertRaisesRegex(ValueError, "native Frontier"):
            self.replay(requests, batch=False)
        jobs, stats = self.replay(requests, multi=False, batch=False)
        self.assertEqual(jobs["reused"].tolist(), [0, 256])
        self.assertEqual(jobs["first"].tolist(), [10, 20])
        self.assertEqual(stats.multi_prefill_steps, 0)

    def test_sequence_limit_and_scoring_cutoffs(self):
        requests = [(0, 16, j) for j in range(33)]
        jobs, stats = self.replay(requests, prefill_limit=40, spec=Spec(0, 15, 0, 1))
        self.assertEqual(jobs["first"].tolist(), [10]*32 + [20])
        self.assertEqual((stats.max_prefill_batch, stats.busy, stats.device), (32, 15, 12))

    def test_w1_parity_without_decode(self):
        # Distinct suffixes ensure both block sizes see exactly the same hits.
        spec = Spec(0, 5000, 0, 1)
        rows, requests = [], []
        for i, n in enumerate((768, 16384, 1024, 8192, 4096, 1024) * 6):
            at = i // 6 * 7
            blocks = (i % 2,) * 2 + (i + 10,) * (n // 256 - 2)
            pages = tuple((blocks[k // 16], k) for k in range(n // 16))
            rows.append((str(i), at, n, blocks))
            requests.append(PageRequest(str(i), at, n, 1, pages))
        data = prepare(rows, spec, 0)
        timing = NativeTiming(lambda *args: (10., 8.), predict_batch=lambda *args: (13., 11.))
        _, grid = run._grid(timing)
        cfg = Config(multi_prefill=True, engines_per_service=1)
        route, policy = run.mx.CONTROL
        jobs, stats = run.replay(self.lib, grid, data, run.pack(data, 17), route, policy, spec, cfg)
        sim = CacheReplay(cfg, route, policy, 17, model=timing.new_clock())
        expected = sim.run(requests, 0, spec.window_ms)
        self.assertGreater(stats.multi_prefill_steps, 0)
        self.assertEqual(stats.multi_prefill_steps, sim.model.counters["multi_prefill_steps"])
        for field in ("service", "engine", "reused", "admitted", "prefill_start", "first"):
            self.assertEqual(jobs[field].tolist(), [getattr(j, field) for j in expected], field)


if __name__ == "__main__":
    unittest.main()

"""Exercise the native routing views independently of execution cache reuse."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np

from simulator.policies.engine import CACHE, FIXED
from simulator.prefill.replay import compile_kernel, open_kernel, pack, replay
from tools.demo import write_timing
from .run import CONFIG, LENGTH_ROUTING, _grid
from .workload import Spec, prepare


class ObservationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        path = Path(folder.name)
        write_timing(path)
        cls.lib = open_kernel(compile_kernel(path))
        cls.grid = _grid(path)[1]

    def simulate(self, times, length=512, route="weighted", policy=CACHE, *, warm=0,
                 services=0., buckets=0., weights=(1., 1.), **options):
        spec = Spec(0, 60_000, warm, 1)
        chain = tuple(range(length // 256))
        data = prepare([(str(i), at, length, chain) for i, at in enumerate(times)], spec, 0)
        rows = pack(data, 7)
        rows["service_draw"], rows["bucket_draw"] = services, buckets
        cfg = replace(CONFIG, policy=replace(CONFIG.policy, revised=True, weights=weights, **options))
        return replay(self.lib, self.grid, data, rows, route, policy, spec,
                      config=cfg, length_routing=LENGTH_ROUTING)

    def test_first_request_publishes_before_prefill_but_execution_rechecks(self):
        jobs, stats = self.simulate([0, 1], 768, "cache_aware_pure", warm=1, estimated=True,
                                     services=[0., .99], buckets=[0., .99])
        self.assertEqual(jobs["service"].tolist(), [0, 0])
        self.assertEqual(jobs["bucket"].tolist(), [0, 0])
        self.assertEqual(jobs["reused"].tolist(), [0, 512])
        self.assertEqual((stats.service_n, stats.engine_n, stats.load_n), (1, 1, 1))
        self.assertEqual((stats.service_false, stats.engine_false), (1, 1))
        self.assertEqual(stats.service_hit_ae, 1.)  # midpoint at 768
        self.assertAlmostEqual(stats.engine_hit_ae, 512 / 768)
        self.assertEqual(stats.prefill_tokens, 1024)

    def test_owners_share_ttl_but_engine_indices_are_service_local(self):
        opts = dict(route="cache_aware", estimated=True, prefix_ttl_ms=10.,
                    cache_hit_weight=0., prefill_bs_weight=0., prefix_match_weight=0., load_weight=0.)
        # The second member at t=7 keeps the first alive past t=10. At
        # t=24 the key expires exactly, even though the owner has not changed.
        _, stats = self.simulate([0, 7, 14, 24], services=[0., .99, 0., 0.], **opts)
        self.assertEqual((stats.service_predicted, stats.engine_predicted), (1, 0))
        _, stats = self.simulate([0, 7, 14, 24], buckets=[0., .99, 0., 0.], **opts)
        self.assertEqual((stats.service_predicted, stats.engine_predicted), (2, 1))
        _, stats = self.simulate([0, 1], length=255, **opts)
        self.assertEqual((stats.service_predicted, stats.engine_predicted), (0, 0))

    def test_service_boundary_includes_completions_before_same_time_arrivals(self):
        times = [0, 0, 14, 15]
        jobs, stats = self.simulate(times, 8192, "cache_aware", FIXED, services=.4,
                                    reported=True, report_ms=10, report_delay_ms=5)
        self.assertEqual(jobs["service"].tolist(), [0, 0, 0, 1])
        self.assertEqual(stats.load_ae, 3 / 8)
        # Place the next boundary exactly on the first completion.
        first = jobs["first"][0]
        _, stats = self.simulate([0, first], 8192, reported=True, report_ms=first)
        self.assertEqual(stats.load_ae, 0.)
        live, _ = self.simulate(times, 8192, "cache_aware", FIXED, services=.4)
        immediate, stats = self.simulate(times, 8192, "cache_aware", FIXED, services=.4,
                                         reported=True, report_ms=0.)
        np.testing.assert_array_equal(live, immediate)
        self.assertEqual(stats.load_ae, 0.)

    def test_engine_reports_skip_service_sampling_and_queues_are_live(self):
        live, _ = self.simulate([0, 1], reported=True, buckets=[0., .45])
        delayed, _ = self.simulate([0, 1], reported=True, report_delay_ms=2, buckets=[0., .45])
        self.assertEqual(live["bucket"].tolist(), [0, 1])
        self.assertEqual(delayed["bucket"].tolist(), [0, 0])
        queued, _ = self.simulate([0, 0, 0], reported=True, report_delay_ms=100, prefill_limit=1)
        self.assertEqual(queued["bucket"].tolist(), [0, 0, 1])
        self.assertGreaterEqual(queued["admitted"][1], queued["first"][0])

    def test_balanced_samples_completed_work_and_expires_old_bins(self):
        jobs, _ = self.simulate([0, 100, 1000, 30000], 100, "cache_aware_balanced",
                                services=.3, reported=True)
        self.assertEqual(jobs["service"].tolist(), [0, 0, 1, 0])

    def test_binpack_priority_and_weighted_tie(self):
        jobs, _ = self.simulate([0], route="bin_pack", services=.4, weights=(1., 3.))
        self.assertEqual(jobs["service"][0], 1)
        jobs, _ = self.simulate([0], route="bin_pack", services=.99, service_order=(0., 1.))
        self.assertEqual(jobs["service"][0], 0)

"""PD placement and budget checks independent of traces and timing tables."""
from dataclasses import replace
import unittest

from simulator.policies.base import Load, PolicyConfig
from simulator.policies.engine.pd_prefill import (
    EMPTY, MAX_INT, Capacity, PDPlacement, fallback_penalty, feasible,
    load_score, predict_after_insert, sample_size,
)


IDLE = Load(0, 0, 0, 0, 0, 0.)


class BudgetTests(unittest.TestCase):
    def test_java_scheduler_vectors(self):
        self.assertEqual([feasible(n, 100, 300) for n in (100, 200, 300)], [True, False, True])
        self.assertEqual([sample_size(n, .1, 3, 16) for n in (2, 20, 1000)], [2, 3, 16])
        self.assertEqual(load_score(MAX_INT, 0, 1000), 0)
        self.assertEqual(load_score(400, 300, 1000), 900)
        self.assertEqual(load_score(MAX_INT, MAX_INT, 1000), 1000)
        self.assertEqual(fallback_penalty(200, 100, 500), 100)
        self.assertEqual(fallback_penalty(200, 50, 250), 50)

    def test_java_estimator_vectors(self):
        # PrefillBudgetEstimatorTest covers head, tail and disabled terms.
        for args, expected in [
            ((MAX_INT, 0, 200), (12288, 0)),
            ((28672, 8193, 200), (12288, 12289)),
            ((28672, 20480, 20479), (8192, 36865)),
            ((28672, 8193, 30000), (28672, 40961)),
            ((28672, 8193, 200, 4096, 1., 2.), (8192, 8193)),
            ((28672, 8193, 200, 0), (28672, 8193)),
            ((700, 201, 200, 100), (400, 401)),
            ((-1, -1, 200), (12288, MAX_INT)),
            ((4096, 0, 1, 4096, 524289., 0.), (MAX_INT, 0)),
        ]:
            with self.subTest(args=args):
                self.assertEqual(predict_after_insert(*args), expected)

    def test_partial_frames_and_empty_flush(self):
        c = Capacity()
        c.report(1, len1=80, len2=400)
        self.assertEqual(c.read(99.9), EMPTY)
        self.assertEqual(c.read(100), (80, 400))
        c.report(100, len1=-1)
        self.assertEqual(c.read(199), (80, 400))
        self.assertEqual(c.read(200), (MAX_INT, 400))
        c.report(210, len2=-1)
        self.assertEqual(c.read(300), (MAX_INT, MAX_INT))
        c.empty(301)
        self.assertEqual(c.read(399), (MAX_INT, MAX_INT))
        self.assertEqual(c.read(400), EMPTY)

    def test_stale_frame_checked_every_two_seconds(self):
        c = Capacity()
        c.report(1001, len1=150, len2=500)
        # Renewal at 15 s republishes the local frame. Its age crosses
        # 15 s just after the 16 s check, so expiry occurs at 18 s.
        self.assertEqual(c.read(17999), (150, 500))
        self.assertEqual(c.read(18000), EMPTY)


class PlacementTests(unittest.TestCase):
    def test_six_engines_full_sample_keeps_load_and_budget_filters(self):
        loads = [replace(IDLE, running=32), IDLE, IDLE, IDLE, IDLE, IDLE]
        for draw in (.01, .5, .99):
            pd = PDPlacement(6, PolicyConfig(pd_sample_ratio=1.), 32, 512000)
            pd.capacities[1].report(1, len1=10, len2=500)
            for i in (2, 3, 4):
                pd.capacities[i].report(1, len1=8192, len2=0)
            observed = []
            pd.observe_candidates = lambda *args: observed.append(args)
            self.assertEqual(pd.choose(200, loads, draw, 100), 5)
            self.assertEqual(observed, [(100, 4, 4, False)])

    def test_predict_before_admission_and_renew(self):
        pd = PDPlacement(2, PolicyConfig(), 32, 512000)
        loads = [replace(IDLE, hit=1.), IDLE]
        self.assertEqual(pd.choose(8192, loads, .2, 1), 0)
        a, b = pd.capacities
        self.assertEqual((a.local, a.visible, b.visible), (EMPTY, (16384, 4097), EMPTY))
        # Identical load snapshots, but the first bucket is already charged.
        self.assertEqual(pd.choose(200, loads, .2, 2), 1)
        self.assertEqual(a.read(14999), (16384, 4097))
        self.assertEqual(a.read(15000), EMPTY)

    def test_dirty_local_update_overwrites_later_prediction(self):
        pd = PDPlacement(1, PolicyConfig(), 32, 512000)
        c = pd.capacities[0]
        c.report(1, len1=28672, len2=8193)
        pd.choose(200, [IDLE], .2, 100)
        self.assertEqual(c.visible, (12288, 12289))
        c.empty(150)
        pd.choose(200, [IDLE], .2, 160)
        self.assertEqual(c.read(199), (8192, 16385))
        self.assertEqual(c.read(200), EMPTY)

    def test_fallback_excludes_overloaded_and_ranks_by_nearest_bound(self):
        pd = PDPlacement(5, PolicyConfig(pd_min_sample=1, pd_max_sample=1), 32, 512000)
        loads = [replace(IDLE, running=32), replace(IDLE, prefilling=4),
                 replace(IDLE, prefill_tokens=65536), IDLE, IDLE]
        pd.capacities[3].report(1, len1=100, len2=300)
        pd.capacities[4].report(1, len1=50, len2=250)
        self.assertEqual(pd.choose(200, loads, .2, 100), 4)
        self.assertEqual((pd.overloaded, pd.rejected, pd.fallbacks), (0, 2, 1))

    def test_all_overloaded_keep_minimum_sum_before_budget_filter(self):
        pd = PDPlacement(3, PolicyConfig(), 32, 512000)
        loads = [replace(IDLE, running=4, prefilling=4, prefill_tokens=n) for n in (500, 400, 400)]
        pd.capacities[1].report(1, len1=100, len2=300)
        self.assertEqual(pd.choose(200, loads, .2, 100), 2)
        self.assertEqual((pd.overloaded, pd.rejected, pd.fallbacks), (1, 1, 0))

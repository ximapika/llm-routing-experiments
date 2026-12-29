"""Synthetic timelines for W2 short-request waiting diagnostics."""
from types import SimpleNamespace
import unittest

import numpy as np

from simulator.prefill.replay import JOB
from .blocking import blocking_summary
from .workload import LONG, SHORT, Spec


def window(*rows):
    """Each row gives length, arrival, admission, start, first, service, engine."""
    data = SimpleNamespace(lengths=[r[0] for r in rows], arrival=[r[1] for r in rows])
    jobs = np.zeros(len(rows), dtype=JOB)
    for j, (_, _, admitted, start, first, service, engine) in enumerate(rows):
        jobs[j] = (first, start, admitted, service, engine, 0, 0)
    return data, jobs


class BlockingTests(unittest.TestCase):
    def test_overlap_counts_shared_step_once(self):
        data = window((LONG, 0, 0, 0, 40, 0, 0),
                      (LONG, 5, 5, 30, 60, 0, 0),
                      (SHORT, 20, 45, 60, 70, 0, 0))
        result = blocking_summary([data], Spec(0, 100, 0, 1))
        self.assertEqual(result["short_pre_admit_long_overlap_mean_ms"], 25)
        self.assertEqual(result["short_wait_long_overlap_mean_ms"], 40)
        self.assertEqual(result["short_direct_long_mean_ms"], 15)

    spec = Spec(0, window_ms=100, warmup_ms=10)

    def test_warmup_execution_crosses_admission(self):
        data = window((SHORT, 1, 1, 1, 4, 0, 0),
                      (LONG, 5, 5, 5, 25, 0, 0),
                      (SHORT, 10, 16, 25, 26, 0, 0))
        result = blocking_summary([data], self.spec)
        self.assertEqual(result["short_n"], 1)
        self.assertEqual(result["short_wait_p90_ms"], 15)
        self.assertEqual(result["short_pre_admit_long_overlap_mean_ms"], 6)
        self.assertEqual(result["short_post_admit_long_overlap_mean_ms"], 9)
        self.assertEqual(result["short_wait_long_overlap_pct"], 100)
        self.assertEqual(result["short_direct_long_mean_ms"], 9)
        self.assertEqual(result["short_direct_long_pct"], 100)

    def test_pre_admit_only_is_not_direct_blocking(self):
        data = window((LONG, 0, 0, 1, 20, 0, 0),
                      (SHORT, 12, 20, 20, 21, 0, 0))
        result = blocking_summary([data], self.spec)
        self.assertEqual(result["short_pre_admit_long_overlap_pct"], 100)
        self.assertEqual(result["short_post_admit_long_overlap_pct"], 0)
        self.assertEqual(result["short_post_admit_long_overlap_req_pct"], 0)
        self.assertEqual(result["short_direct_long_pct"], 0)

    def test_multiple_prefills_and_independent_windows(self):
        # After assignment a short job waits behind two long prefills and one
        # middle-sized prefill. Only the last long prefill immediately precedes it.
        first = window((LONG, 0, 0, 5, 25, 0, 1),
                       (LONG - 1, 1, 1, 25, 30, 0, 1),
                       (LONG, 2, 2, 30, 45, 0, 1),
                       (SHORT, 10, 20, 45, 50, 0, 1))
        second = window((SHORT, 10, 10, 10, 11, 0, 1))
        result = blocking_summary([first, second], self.spec)
        self.assertEqual(result["short_n"], 2)
        self.assertEqual(result["short_wait_mean_ms"], 17.5)
        self.assertEqual(result["short_wait_p90_ms"], 35)
        self.assertEqual(result["short_wait_long_overlap_p90_ms"], 30)
        self.assertAlmostEqual(result["short_wait_long_overlap_pct"], 100 * 30 / 35)
        self.assertEqual(result["short_post_admit_long_overlap_pct"], 80)
        self.assertEqual(result["short_post_admit_long_overlap_req_pct"], 50)
        self.assertEqual(result["short_direct_long_pct"], 50)
        self.assertEqual(result["short_direct_long_mean_ms"], 7.5)

    def test_no_long_on_final_engine(self):
        # A long on the original bucket and a long on another service are irrelevant.
        data = window((LONG, 1, 1, 1, 70, 0, 0),
                      (LONG, 2, 2, 2, 70, 1, 1),
                      (SHORT + 1, 3, 3, 3, 38, 0, 1),
                      (SHORT, 10, 18, 38, 39, 0, 1))
        result = blocking_summary([data], self.spec)
        self.assertEqual(result["short_wait_p90_ms"], 28)
        self.assertEqual(result["short_wait_long_overlap_pct"], 0)
        self.assertEqual(result["short_post_admit_long_overlap_mean_ms"], 0)
        self.assertEqual(result["short_direct_long_pct"], 0)

    def test_drain_and_nonadjacent_long(self):
        data = window((LONG, 90, 90, 95, 115, 0, 0),
                      (SHORT + 1, 95, 96, 115, 120, 0, 0),
                      (SHORT, 99, 105, 120, 122, 0, 0))
        result = blocking_summary([data], self.spec)
        self.assertEqual(result["short_post_admit_long_overlap_mean_ms"], 10)
        self.assertEqual(result["short_wait_long_overlap_mean_ms"], 16)
        self.assertEqual(result["short_direct_long_pct"], 0)

    def test_no_short_arrivals(self):
        data = window((LONG, 10, 10, 10, 30, 0, 0))
        result = blocking_summary([data], self.spec)
        self.assertEqual(result["short_n"], 0)
        self.assertIsNone(result["short_wait_p90_ms"])
        self.assertIsNone(result["short_post_admit_long_overlap_pct"])


if __name__ == "__main__":
    unittest.main()

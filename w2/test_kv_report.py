"""Synthetic checks for paired W2 reports and optional waiting diagnostics."""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from simulator.prefill.replay import JOB
from . import kv_report, run
from .blocking import blocking_summary
from .workload import BLOCK, LONG, SHORT, Spec, prepare


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "metrics.json"
        self.rows = [
            dict(traffic="weighted", batching="fixed-continuous-batching", seed=seed,
                 metrics=dict(ttft_p90_ms=latency),
                 by_input=dict(short=dict(n=2, queue_p90_ms=latency - 1)))
            for seed, latency in ((7, 10), (17, 30))
        ]
        self.path.write_text(json.dumps(dict(runs=self.rows)), encoding="utf-8")

    def test_reference_pairs_by_seed_and_allows_extra_diagnostics(self):
        trials = [dict(row, metrics=dict(row["metrics"], completed_rps=5),
                       blocking=dict(short_n=2)) for row in reversed(self.rows)]
        kv_report.check_reference(trials, self.path)

    def test_reference_rejects_missing_trial_or_changed_measurements(self):
        with self.assertRaises(ValueError):
            kv_report.check_reference(self.rows[:1], self.path)
        for seed in (7, 42):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                kv_report.check_reference([self.rows[0], dict(self.rows[1], seed=seed)], self.path)
        for change in (dict(metrics=dict(ttft_p90_ms=11)),
                       dict(by_input=dict(short=dict(n=2, queue_p90_ms=10)))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                kv_report.check_reference([dict(self.rows[0], **change), self.rows[1]], self.path)


class ReplayTests(unittest.TestCase):
    def test_threshold_comes_from_trial_config(self):
        samples = (np.array([12., 25.]), np.zeros(2), np.array([12., 25.]),
                   np.array([1, 1]), np.zeros(2))
        self.assertEqual(run.band_summary(samples, replace(run.CONFIG, slo_ttft_ms=12))["ttft_pass_pct"], 50.)

    def test_length_roles_follow_configured_service_count(self):
        for n in (6, 9):
            config = replace(run.CONFIG, policy=replace(run.CONFIG.policy, weights=(1.,) * n))
            with self.subTest(services=n):
                roles = run.length_roles(config)
                self.assertEqual(roles, dict(long_services=tuple(range(1, n)), split=24_576,
                                             short_max=49_152, long_min=12_288, weight=5.0))
                with patch.object(run, "replay_prefill") as kernel:
                    run.replay(None, None, None, None, "length_aware", run.ENGINES[0], None, config)
                self.assertEqual(kernel.call_args.kwargs["length_routing"], roles)
        self.assertEqual(run.length_roles(run.CONFIG), run.LENGTH_ROUTING)

    def test_observer_pools_both_windows_without_changing_trial(self):
        spec = Spec(0, window_ms=100, warmup_ms=10, windows=2)
        data = [prepare([("warm", 0, LONG, tuple(range(LONG // BLOCK))),
                         ("short", arrival, SHORT, tuple(range(SHORT // BLOCK)))], spec, w)
                for w, arrival in enumerate((10, 18))]
        jobs = np.array([(30., 0., 0., 0, 0, -1, 0), (31., 30., 20., 0, 0, -1, 0)], dtype=JOB)
        config = replace(run.CONFIG, policy=replace(run.CONFIG.policy, weights=(1.,) * 6))
        meter = Mock()
        meter.results.return_value = dict(gpu_util_pct=0., mfu_pct=0.)
        key = (*run.mx.REFERENCE, 7)
        with patch.multiple(run, create=True, _spec=spec, _data=data, _config=config, _meter=meter,
                            _lib=None, _timing=None, paired=lambda seed: [None, None],
                            replay=Mock(return_value=(jobs, run.Usage()))):
            original = run.trial(key)
            observed = run.trial(key, observer=blocking_summary)
        meter.results.assert_called_with(12, spec.scored_ms)
        self.assertNotIn("blocking", original)
        diag = observed.pop("blocking")
        self.assertEqual(original, observed)
        self.assertEqual(diag["short_n"], 2)
        self.assertEqual(diag["short_wait_p90_ms"], 20)
        self.assertEqual(diag["short_wait_p90_ms"], original["by_input"]["short"]["queue_p90_ms"])
        self.assertEqual(diag["short_post_admit_long_overlap_mean_ms"], 10)


if __name__ == "__main__":
    unittest.main()

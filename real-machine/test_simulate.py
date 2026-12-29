"""Deterministic CPU checks for event capture. No trace or vLLM installation."""
from array import array
from dataclasses import replace
from itertools import product
import json
import unittest

from simulate import simulate, summarize
from simulator.frontier.native import NativeTiming
from simulator.frontier_cache import CacheReplay, PageRequest
from simulator.matrix import CONTROL, ENGINES, ROUTES
from simulator.policies.base import PolicyConfig
from simulator.policies.engine import TPS
from simulator.policies.engine.tps import TPSReplay
from simulator.simulation import Config


def request(i, at, n=512, out=4):
    return PageRequest(str(i), at, n, out, array("I", range(1, n // 16 + 1)),
                       user_location=0.5, affinity_bucket=42, sticky_bucket=21)


class SimulateTest(unittest.TestCase):
    def test_capture_preserves_multi_prefill_request_boundaries(self):
        model = replace(self.model, predict_batch=lambda *args: (20., 18.))
        cfg = replace(self.cfg, multi_prefill=True, engines_per_service=1,
                      policy=replace(self.cfg.policy, weights=(1., 1e-6)))
        rows = [request(0, 0, 16), request(1, 0, 32)]
        trial = simulate(cfg, "weighted", "fixed-continuous-batching", 7, rows, model)
        first = trial["steps"][0]
        self.assertEqual(first["q"], 32)
        self.assertEqual([(p["request_id"], p["q"], p["c"]) for p in first["prefills"]],
                         [("0", 16, 0), ("1", 16, 16)])
        self.assertEqual(trial["timing"]["multi_prefill_steps"], 1)

    cfg = Config(policy=PolicyConfig(weights=(1., 1.), revised=True,
                                    estimated=True, reported=True, report_delay_ms=1.),
                 engines_per_service=2, cache_tokens=629824)
    model = NativeTiming(lambda q, c, contexts, idle: (15., 13.))

    def test_all_policies_keep_original_event_order(self):
        rows = [request(i, i // 4 * 10, 8200 if i % 3 == 0 else 513) for i in range(12)]
        rows += [request(12, 1500), request(13, 1501, 1023, 1)]
        for traffic, batching in product(ROUTES, ENGINES):
            with self.subTest(traffic=traffic, batching=batching):
                cls = TPSReplay if batching == TPS else CacheReplay
                direct = cls(self.cfg, traffic, batching, 7, model=self.model.new_clock())
                expected = direct.run(rows, 0, 2000)
                got = simulate(self.cfg, traffic, batching, 7, rows, self.model, end_ms=2000)
                self.assertEqual(got["diagnostics"], direct.diagnostics)
                for row, j in zip(got["jobs"], expected):
                    for k in ("arrival", "service", "engine", "bucket", "first", "finish",
                              "prefill_start", "admitted", "generated", "reused"):
                        self.assertEqual(row[k], getattr(j, k))
                json.dumps(got, allow_nan=False)

    def test_chunk_decode_and_cached_prefix(self):
        rows = [request(0, 0, 8200, 3), request(1, 1500, 8200, 1)]
        result = simulate(self.cfg, *CONTROL, 7, rows, self.model)
        steps = result["steps"]
        self.assertEqual([(s["q"], s["c"]) for s in steps[:2]], [(8192, 0), (8, 8192)])
        self.assertEqual([s["contexts"] for s in steps[2:4]], [[8200], [8201]])
        self.assertEqual(result["jobs"][1]["reused"], 8192)
        self.assertIsNone(result["jobs"][1]["tpot_ms"])
        self.assertEqual(result["metrics"]["tpot_samples"], 1)
        self.assertAlmostEqual(result["metrics"]["kv_reuse_pct"], 100*8192/16400)
        warm = summarize(result["jobs"], warmup_ms=1000, end_ms=1510)
        self.assertEqual(warm["completed_rps"], 0)
        self.assertIsNone(warm["tpot_p90_ms"])

    def test_reject_incomplete_or_duplicate_requests(self):
        row = request(0, 0)
        for rows in ([], [row, row], [replace(row, pages=[])], [replace(row, output_tokens=0)]):
            with self.assertRaises(ValueError):
                simulate(self.cfg, *CONTROL, 7, rows, self.model)


if __name__ == "__main__":
    unittest.main()

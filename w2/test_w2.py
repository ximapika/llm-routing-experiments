"""Synthetic W2 checks. No trace or fitted timing files are required."""
import gzip
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from tools.demo import write_timing
from . import run
from .analyze import compare, density, reusable_tokens, summarize
from .workload import LIMIT, Spec, load, prepare, sample_indices


class InputTests(unittest.TestCase):
    def test_windows_filter_and_sort(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "input.jsonl.gz"
            with gzip.open(path, "wt") as f:
                for t, length in [(99, 2), (120, 512), (100, 12), (120, 1), (150, LIMIT+1),
                                  (200, 80), (210, 255), (300, 256)]:
                    f.write(json.dumps(dict(request_id=f"{t}-{length}", arrival_ms=t,
                                            input_tokens=length, block_hashes=[1]*(length//256))) + "\n")
            (a, b), _ = load(path, Spec(100, 100, 10, 1, windows=2))
            (merged,), (full,) = load(path, Spec(100, 200, 10, 1), include_full=True)
        self.assertEqual(merged.ids, a.ids + b.ids)
        self.assertEqual(merged.arrival.tolist(), [0, 20, 20, 100, 110])
        self.assertEqual(merged.meta["scored"], 4)
        self.assertEqual(merged.meta["eligible_scored"], 4)
        self.assertEqual(merged.meta["eligible"], 5)
        self.assertEqual(merged.meta["excluded"], 1)
        self.assertEqual(full.meta["end_ms"], 300)
        self.assertEqual(a.ids, ["100-12", "120-512", "120-1"])
        self.assertEqual(a.meta["scored"], 2)
        self.assertEqual(a.meta["excluded"], 1)
        self.assertEqual(b.ids, ["200-80", "210-255"])
        self.assertEqual(b.meta["scored"], 1)
        self.assertEqual(b.paths.shape, (0, 2))

    def test_inconsistent_blocks_and_ids(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "input.jsonl"
            row = dict(request_id="r1", arrival_ms=1, input_tokens=256, block_hashes=["one"])
            for change in [dict(block_hashes=[]), dict(request_id=1), dict(block_hashes=[2]), {}]:
                with self.subTest(change=change):
                    path.write_text(json.dumps(row) + "\n" + json.dumps(dict(row, **change)))
                    with self.assertRaisesRegex(ValueError, "line 2"):
                        load(path, Spec(0, 100, 0, 1))

    def test_fixed_size_sample_by_phase_and_id(self):
        spec = Spec(0, 100, 3, 2)
        rows = [(str(i), i, 256, (i,)) for i in range(8)]
        ix = sample_indices(rows, spec)
        self.assertEqual(ix, sorted(ix))
        self.assertEqual(sum(i < 3 for i in ix), 2)
        self.assertEqual(sum(i >= 3 for i in ix), 3)
        self.assertEqual(ix, sample_indices([(uid, t, 42, ()) for uid,t,_,_ in rows], spec))
        with self.assertRaisesRegex(ValueError, "No scored"):
            prepare(rows[:3], spec, 0)

    def test_shared_history_requires_strictly_earlier_full_prefix(self):
        spec = Spec(0, 100, 10, 1)
        rows = [("warm", 9, 513, (1, 2)), ("a", 10, 513, (1, 3)), ("b", 10, 513, (1, 3)),
                ("c", 11, 512, (1, 3)), ("d", 12, 513, (1, 3)), ("e", 13, 513, (2, 3))]
        full, selected = prepare(rows, spec, 0), prepare(rows[1:], spec, 0)
        self.assertEqual(reusable_tokens(full).tolist(), [0, 256, 256, 256, 512, 0])
        report = summarize([compare(full, selected, spec)])
        self.assertEqual(report["sample_composition_delta_pp"], 0)
        self.assertAlmostEqual(report["removed_history_delta_pp"], -100 * 512 / (513*4+512))

    def test_density_integrates_to_one_even_for_identical_lengths(self):
        for values in [[1], [LIMIT, LIMIT], [20, 20, 100, 200]]:
            x, y, _ = density(values)
            self.assertAlmostEqual(float(np.sum((y[1:] + y[:-1]) * .5 * np.diff(x))), 1.0)


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        path = Path(folder.name)
        write_timing(path)
        cls.lib = run.open_kernel(run.compile_kernel(path))
        cls.model, cls.grid = run._grid(path)
        cls.spec = Spec(0, 30_000, 6_000, 1)

    def test_service_roles_and_complete_block_reuse(self):
        chain = tuple(range(192))
        rows = [("short", 0, 42, ()), ("long", 6000, 49_153, chain),
                ("repeat", 21_000, 49_153, chain)]
        data = prepare(rows, self.spec, 0)
        inputs = run.pack(data, 7)
        inputs["service_draw"] = inputs["bucket_draw"] = [.99, .99, .1]
        jobs, stats = run.replay(self.lib, self.grid, data, inputs, "length_aware",
                                 "cache-aware-batching", self.spec)
        self.assertEqual(jobs["service"].tolist(), [0, 8, 8])
        self.assertEqual(jobs["engine"][1:].tolist(), [1, 1])
        self.assertEqual(jobs["reused"].tolist(), [0, 0, 49_152])
        self.assertEqual(stats.prefill_tokens, 42 + 49_153 + 1)
        self.assertEqual(stats.prefill_chunks, 1 + 7 + 1)

    def test_recheck_residency_after_queueing(self):
        # Both placements see an empty cache. The second job waits for the
        # first one, then recomputes the final block to produce its first token.
        data = prepare([("a", 6000, 512, (1, 2)), ("b", 6000, 512, (1, 2))], self.spec, 0)
        inputs = run.pack(data, 7)
        inputs["bucket_draw"] = 0.
        jobs, _ = run.replay(self.lib, self.grid, data, inputs, "length_aware",
                             "cache-aware-batching", self.spec)
        self.assertEqual(jobs["reused"].tolist(), [0, 256])
        self.assertEqual(jobs["first"][0], jobs["prefill_start"][1])

    def test_scoring_by_arrival_and_completion(self):
        rows = [("warm", 5999, 256, (1,)), ("scored", 29_999, 768, (1, 1, 1))]
        data = prepare(rows, self.spec, 0)
        jobs, stats = run.replay(self.lib, self.grid, data, run.pack(data, 7),
                                 *run.mx.REFERENCE, self.spec)
        result, _ = run.score(data, jobs, stats, self.spec, run.Meter(self.model))
        self.assertEqual(result["counts"]["tokens"], 768)
        self.assertEqual(result["counts"]["completed_inputs"], 256)
        self.assertGreater(result["drain_ms"], 0)

    def test_all_pairs_and_fallbacks(self):
        rows = [(str(i), 6000 + 200*i, n, tuple(range(n//256)))
                for i,n in enumerate([256, 12288, 65536, 384, 8192])]
        data = prepare(rows, self.spec, 0)
        inputs = run.pack(data, 7)
        results = {(r, e): run.replay(self.lib, self.grid, data, inputs, r, e, self.spec)[0]
                   for r in run.ROUTES for e in run.ENGINES}
        self.assertEqual(len(results), 80)
        for e in run.ENGINES:
            for r in ("user_weighted", "session_affinity_hrw"):
                np.testing.assert_array_equal(results[r, e], results["weighted", e])
        for r in run.ROUTES:
            np.testing.assert_array_equal(results[r, "tps-batching"], results[r, "dynamic-continuous-batching"])
            np.testing.assert_array_equal(results[r, "multi-stage-batching"], results[r, "cache-aware-batching"])


if __name__ == "__main__":
    unittest.main()

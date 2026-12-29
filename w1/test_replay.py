"""Small deterministic replay checks that need no external data."""
from dataclasses import replace
import gzip
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

from tools.demo import write_timing
from simulator.frontier_cache import PagePool, PageRequest
from simulator.frontier.time import timing_metadata
from .run import run_window
from .workload import PrefixIndex, load_windows, message_blocks


class PrefixTests(unittest.TestCase):
    def test_prefix_and_page_lifetime(self):
        index = PrefixIndex()
        req = PageRequest("a", 0, 48, 2, index.pages([1, 2, 3], 48))
        other = replace(req, pages=index.pages([1, 5, 3], 48))
        pool = PagePool(48)
        pool.reserve(req)
        self.assertEqual(pool.peek(req), 0)
        pool.publish(req)
        self.assertEqual(pool.peek(req), 32)  # The final token needs a forward pass.
        self.assertEqual(pool.peek(other), 16)
        pool.release(req)
        pool.reserve(other)
        pool.publish(other)
        pool.release(other)
        self.assertEqual(pool.evictions, 2)
        self.assertEqual(pool.peek(req), 16)

    def test_message_pages(self):
        tools = [{"name": "search"}]
        messages = [{"role": "user", "content": "x" * 2100}]
        index = PrefixIndex()
        original = index.message_pages(message_blocks(tools, messages, 320), 320)
        longer = messages + [{"role": "assistant", "content": "y" * 1000}]
        next_turn = index.message_pages(message_blocks(tools, longer, 800), 800)
        # Two complete 1024-byte blocks. The third changes when messages are appended.
        self.assertEqual(next_turn[:18], original[:18])
        self.assertNotEqual(next_turn[19], original[19])
        separate = index.message_pages(message_blocks([], messages, 320), 320)
        self.assertNotEqual(separate[0], original[0])

    def test_bad_block_count(self):
        with self.assertRaisesRegex(ValueError, "block_hash"):
            PrefixIndex().pages(["x"], 32)


class WindowTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "trace.jsonl.gz"
        self.timing = self.path.parent / "timing"
        write_timing(self.timing)
        with gzip.open(self.path, "wt", encoding="utf-8") as f:
            for arrival in (20000, 11000, 10000, 3100, 1100, 0):
                n = 9000 if arrival == 1100 else 33
                row = dict(request_id=str(arrival), arrival_ms=arrival, input_tokens=n,
                           output_tokens=100 if arrival == 0 else 3, block_hashes=list(range(n // 16)),
                           user_id="u", session_id="s")
                f.write(json.dumps(row) + "\n")
        self.windows = load_windows(self.path, 0, 10_000, 1000, windows=2)

    def replay(self, window, native=False):
        return run_window(*self.windows[window], "user_weighted", "sticky-session-batching", 7, native,
                          timing_dir=self.timing, warmup_ms=1000)

    def test_single_window_keeps_prefixes_and_scores_through_midpoint(self):
        with gzip.open(self.path, "wt", encoding="utf-8") as f:
            for at, key in [(0, "a"), (120_000, "b"), (600_000, "b"),
                            (720_000, "a"), (1_200_000, "outside")]:
                row = dict(request_id=str(at), arrival_ms=at, input_tokens=33, output_tokens=3,
                           block_hashes=[key, "tail"], user_id="u", session_id="s")
                print(json.dumps(row), file=f)
        [(rows, meta)] = load_windows(self.path, 0)
        self.assertEqual([r.arrival_ms for r in rows], [0, 120_000, 600_000, 720_000])
        self.assertEqual(meta["end_ms"], 1_200_000)
        self.assertEqual(meta["scored_requests"], 3)
        self.assertNotEqual(rows[0].pages, rows[1].pages)
        self.assertEqual(rows[1].pages, rows[2].pages)
        self.assertEqual(rows[0].pages, rows[3].pages)
        result, _ = run_window(rows, meta, "user_weighted", "sticky-session-batching", 7,
                               False, timing_dir=self.timing)
        self.assertEqual(result["counts"]["cached"], 64)

    def test_window_count_and_explicit_duration(self):
        self.assertEqual(load_windows(self.path, 0, 10_000, 1000), self.windows[:1])
        with self.assertRaisesRegex(ValueError, "windows"):
            load_windows(self.path, 0, windows=0)

    def test_scale_preserves_phase_and_original_clock(self):
        from w1.run import scale_arrivals
        scaled, warm = scale_arrivals(self.windows, 1000, .8)
        self.assertEqual(warm, 1250)
        self.assertEqual(scaled[1][1]["source_start_ms"], 10000)
        self.assertEqual(scaled[1][1]["end_ms"], 12500)
        self.assertEqual([r.arrival_ms for r in scaled[1][0]], [0, 1250])
        self.assertEqual([r.arrival_ms for r in self.windows[1][0]], [10000, 11000])
        for rows, meta in scaled:
            self.assertEqual(sum(r.arrival_ms >= warm for r in rows), meta["scored_requests"])
        with self.assertRaises(ValueError):
            scale_arrivals(self.windows, 1000, 0)

    def test_window_boundaries_and_mixed_steps(self):
        self.assertEqual([meta["requests"] for _, meta in self.windows], [3, 2])
        first, _ = self.replay(0)
        self.assertEqual(first["counts"]["requests"], 2)
        self.assertEqual(first["counts"]["completed"], 3)
        self.assertGreater(first["timing"]["mixed_steps"], 0)
        self.assertGreater(first["timing"]["prefill_chunks"], 3)
        second, _ = self.replay(1)
        self.assertEqual(second["counts"]["cached"], 32)
        self.assertEqual(second["timing"]["cached_prefills"], 1)

    @unittest.skipUnless(shutil.which("c++"), "requires a C++17 compiler")
    def test_native_and_python_agree(self):
        self.assertEqual(self.replay(0), self.replay(0, native=True))

    def test_mismatched_timing_tables(self):
        self.assertEqual(timing_metadata(self.timing)["frontier_commit"], "demo")
        with (self.timing / "frontier_grid.json").open("a") as f:
            f.write("\n")
        with self.assertRaisesRegex(ValueError, "does not match"):
            timing_metadata(self.timing)

"""W1 prefix-group sampling on synthetic request streams."""
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import hashlib
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from metrics.report import METRICS, read_results
from simulator.constants import PAGE
from simulator.frontier_cache import PageRequest
from tools.demo import write_timing
from . import run
from .kv_sample import sample_windows
from .workload import PrefixIndex, window_metadata


START, DURATION, WARM = 1_792_636_200_000, 240_000, 120_000
TIMES = (0, 59_999, 60_000, 119_999, 120_000, 120_001, 179_999, 180_000)


def window(families, *, depth=4096, start=START, times=None, label="a"):
    """Differ at the last page of depth, then diverge by request after it."""
    index, rows = PrefixIndex(), []
    for i, family in enumerate(families):
        at = times[i] if times is not None else WARM + i
        blocks = [0] * (depth // PAGE)
        blocks[-1] = family
        blocks.append(f"tail-{i}")
        n = len(blocks) * PAGE + i % PAGE
        req = PageRequest(f"{label}-{i:03}", start + at, n, i + 1, index.pages(blocks, n),
                          .5 if i % 2 else None, i if i % 3 else None, i)
        rows.append(req)
    return rows, window_metadata(rows, start, start + DURATION, WARM, 0)


class SamplingTests(unittest.TestCase):
    def test_deterministic_whole_families_across_warmup_and_independent_windows(self):
        data = [window("abcdcadb", times=TIMES),
                window("aabbccdd", times=TIMES, start=START + DURATION, label="b")]
        before = deepcopy(data)
        sampled, audit = sample_windows(data, WARM, .5, seed=7)
        self.assertEqual((sampled, audit), sample_windows(data, WARM, .5, seed=7))
        self.assertEqual(data, before)
        self.assertEqual(len(sampled), 2)
        self.assertEqual(len(audit["windows"]), 2)
        for (source, old), (rows, meta), detail in zip(data, sampled, audit["windows"]):
            self.assertEqual(len(rows), 4)
            self.assertEqual(meta["scored_requests"], 2)
            self.assertEqual(detail["source_fingerprint"], old["fingerprint"])
            self.assertNotEqual(meta["fingerprint"], old["fingerprint"])
            chosen = {r.pages[4096 // PAGE - 1] for r in rows}
            self.assertEqual(len(chosen), 2)
            self.assertEqual(rows, [r for r in source if r.pages[4096 // PAGE - 1] in chosen])
            self.assertEqual((meta["start_ms"], meta["end_ms"]), (old["start_ms"], old["end_ms"]))
            self.assertEqual(meta["requests"], len(rows))
            self.assertEqual(meta["input_tokens"], sum(r.input_tokens for r in rows))
            self.assertEqual(meta["output_tokens"], sum(r.output_tokens for r in rows))
            self.assertEqual(meta["scored_input_tokens"], sum(r.input_tokens for r in rows[2:]))
            self.assertEqual(meta["longest"], max(r.input_tokens + r.output_tokens for r in rows))
            for key in ("sticky_bucket", "user_location", "affinity_bucket"):
                self.assertEqual(meta["present"][key], sum(getattr(r, key) is not None for r in rows))
            digest = hashlib.sha256()
            for r in rows:
                fields = [r.request_id, r.arrival_ms, r.input_tokens, r.output_tokens,
                          r.user_location, r.affinity_bucket, r.sticky_bucket]
                digest.update(json.dumps(fields, separators=(",", ":")).encode())
                digest.update(r.pages)
            self.assertEqual(meta["fingerprint"], digest.hexdigest())

    def test_relative_minutes_and_separate_total_and_warmup_quotas(self):
        def draw(start):
            source = window("abcdefgh", times=TIMES, start=start)
            [(rows, meta)], audit = sample_windows([source], WARM, .6, seed=3)
            # round(8 * .6) - round(4 * .6) = 3, not round(4 * .6).
            self.assertEqual(len(rows), 5)
            self.assertEqual(sum(r.arrival_ms < start + WARM for r in rows), 2)
            self.assertEqual(meta["scored_requests"], 3)
            info = audit["windows"][0]
            minutes = Counter(t // 60_000 for t in TIMES)
            chosen = Counter((r.arrival_ms - start) // 60_000 for r in rows)
            loss = sum(abs(chosen[k] - .6 * count) for k, count in minutes.items()) / len(TIMES)
            loss += sum(abs(meta[k] / source[1][k] - .6) for k in ("input_tokens", "output_tokens"))
            self.assertAlmostEqual(info["profile_distance"], loss)
            return [r.request_id for r in rows], info["chosen_candidate"], info["profile_distance"]
        self.assertEqual(draw(0), draw(START + 31_000))

    def test_full_fraction_and_message_estimate_counts(self):
        rows, meta = window("abcdefgh", times=TIMES)
        estimated = {r.request_id for r in rows[::2]}
        source = [(rows, dict(meta, message_estimates=len(estimated)))]
        self.assertEqual(sample_windows(source, WARM, 1)[0], source)
        [(selected, sampled)], _ = sample_windows(source, WARM, .5, estimated_ids=estimated)
        self.assertEqual(sampled["message_estimates"], sum(r.request_id in estimated for r in selected))
        [(selected, sampled)], _ = sample_windows([(rows, dict(meta, message_estimates=len(rows)))], WARM, .5)
        self.assertEqual(sampled["message_estimates"], len(selected))

    def test_oversized_group_refines_to_first_usable_depth(self):
        for depth in (8192, 12288, 16384):
            with self.subTest(depth=depth):
                source = window("ab" * 33, depth=depth)
                [(rows, _)], audit = sample_windows([source], WARM, .5)
                detail = audit["windows"][0]
                self.assertEqual((detail["groups"], detail["largest_group"]), (2, 33))
                self.assertIn(rows, (source[0][::2], source[0][1::2]))

    def test_short_and_still_oversized_prefixes_fall_back_to_request_ids(self):
        for size, depth in ((8, 2048), (66, 16384)):
            with self.subTest(depth=depth):
                source = window("z" * size, depth=depth)
                [(rows, _)], audit = sample_windows([source], WARM, .5)
                self.assertEqual(len(rows), size // 2)
                detail = audit["windows"][0]
                self.assertEqual((detail["groups"], detail["largest_group"]), (size, 1))

    def test_unreachable_quota_does_not_split_group_at_limit(self):
        with self.assertRaises(ValueError):
            sample_windows([window("z" * 64)], WARM, .5)

    def test_invalid_fraction_or_candidate_count(self):
        source = [window("abcd")]
        for fraction in (0, -.1, 1.1, float("nan"), .01):
            with self.subTest(fraction=fraction), self.assertRaises(ValueError):
                sample_windows(source, WARM, fraction)
        for candidates in (0, -1, 1.5):
            with self.subTest(candidates=candidates), self.assertRaises(ValueError):
                sample_windows(source, WARM, .5, candidates=candidates)


class SamplingEntryTests(unittest.TestCase):
    def test_incompatible_options_rejected_before_loading_a_trace(self):
        for flags in (["--rate", ".8", "--sample-fraction", ".8"], ["--samples", "2"],
                      ["--sample-seed", "1"], ["--sample-fraction", "nan"],
                      ["--sample-fraction", ".8", "--candidates", "0"]):
            with self.subTest(flags=flags), patch("sys.argv", ["w1", *flags]), redirect_stderr(StringIO()):
                with self.assertRaises(SystemExit) as caught:
                    run.main()
                self.assertEqual(caught.exception.code, 2)

    def test_multi_sample_output_and_rate_compatibility(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            trace = root / "tiny.jsonl"
            write_timing(root / "timing")
            with trace.open("w") as file:
                for i, t in enumerate(TIMES):
                    row = dict(request_id=f"r{i}", arrival_ms=START + t, input_tokens=32, output_tokens=4)
                    if t < WARM:
                        row["messages"] = [dict(role="user", content="warmup")]
                    else:
                        row["block_hashes"] = [i, i]
                    print(json.dumps(row), file=file)

            def worker(task):
                route, engine, seed = task
                return dict(traffic=route, batching=engine, seed=seed,
                            metrics={k: seed for fields in METRICS["W1"].values() for k in fields})

            def invoke(name, *flags):
                out = root / name
                argv = ["w1", "--trace", str(trace), "--start-ms", str(START),
                        "--window-ms", str(DURATION), "--warmup-ms", str(WARM), "--workers", "1",
                        "--timing-dir", str(root / "timing"), "--output", str(out), "--python-pool", *flags]
                with patch("sys.argv", argv), patch.object(run, "_worker", worker), \
                        patch.object(run, "_init"), patch.object(run, "SEEDS", (7, 17)), redirect_stdout(StringIO()):
                    run.main()
                return json.loads((out / "results.json").read_text())

            profile = invoke("grouped", "--sample-fraction", ".5", "--sample-seed", "3", "--samples", "2")
            self.assertEqual(profile["seeds"], ["3/7", "3/17", "4/7", "4/17"])
            self.assertEqual((profile["rate"], profile["window_ms"], profile["warmup_ms"]), (1, DURATION, WARM))
            sweep = read_results(root / "grouped/results.json", "W1")
            self.assertEqual(sweep.window_count, 1)
            self.assertEqual(sweep.pooled["Cache", "Cache"]["ttft_p90_ms"], 12)
            errors = StringIO()
            with patch.dict(sys.modules, {"matplotlib": None}), redirect_stderr(errors), redirect_stdout(StringIO()):
                sys.modules.pop("metrics.plot", None)
                run.report_results("W1", root / "grouped")
            self.assertIn("python -m w1.plot", errors.getvalue())
            self.assertTrue((root / "grouped/report.md").is_file())
            self.assertTrue((root / "grouped/summary.csv").is_file())
            for i, entry in enumerate(profile["samples"], 3):
                sample = json.loads((root / "grouped" / f"sample-{i}/results.json").read_text())
                self.assertEqual(entry["windows"], sample["windows"])
                self.assertEqual(entry["sampling"]["seed"], i)
                self.assertEqual(entry["sampling"]["candidates"], 16)
                [meta] = sample["windows"]
                self.assertEqual((meta["requests"], meta["scored_requests"], meta["message_estimates"]), (4, 2, 2))
            scaled = invoke("scaled", "--rate", ".8")
            self.assertNotIn("sampling", scaled)
            self.assertEqual(scaled["windows"][0]["requests"], len(TIMES))
            self.assertEqual((scaled["window_ms"], scaled["warmup_ms"]), (DURATION / .8, WARM / .8))

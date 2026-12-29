"""Check W2 native and normalized input handling using synthetic records."""
import argparse
import gzip
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .workload import Spec, add_arguments, read_windows, resolve_inputs, resolve_trace


class TraceTests(unittest.TestCase):
    def test_native_seconds_tail_blocks_and_ties(self):
        epoch = 1_000_000_000
        after = math.nextafter(float(epoch), math.inf)
        arrivals = [after, after, epoch + 1, epoch + 2]
        sizes = [513, 11, 256, 512]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "example.json.gz"
            with gzip.open(path, "wt", encoding="utf-8") as stream:
                stream.write("\n")
                for i, (ts, n) in enumerate(zip(arrivals, sizes)):
                    row = dict(timestamp=ts, type="text", input_length=n, request_id=5-i,
                               input_block_hash_ids=list(range((n+255)//256)))
                    stream.write(json.dumps(row) + "\n")
            selected, start = resolve_trace(path.parent, None, 1000)
            self.assertEqual((selected, start), (path, epoch * 1000))
            (a, b), _ = read_windows(selected, Spec(start, 2000, 0))
        delta = (after - epoch) * 1000
        self.assertEqual(a, [("5", delta, 513, (0, 1)), ("4", delta, 11, ())])
        self.assertEqual(b, [("3", 0, 256, (0,))])

    def test_cli_defaults_and_explicit_start(self):
        parser = argparse.ArgumentParser()
        add_arguments(parser)
        args = parser.parse_args([])
        self.assertEqual(args.trace, Path(__file__).resolve().parent / "trace")
        self.assertEqual(args.output, Path("artifacts/w2"))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "example.jsonl"
            path.write_text(json.dumps(dict(arrival_ms=600_001.5)))
            for options, count, duration in (([], 1, 1_200_000), (["--windows", "2"], 2, 600_000)):
                args = parser.parse_args(["--trace", str(path), *options])
                selected, spec = resolve_inputs(args)
                self.assertEqual((selected, spec.start_ms), (path, 600_000))
                self.assertEqual((spec.windows, spec.window_ms, spec.warmup_ms), (count, duration, 120_000))
            self.assertEqual(resolve_trace(path, 123, 600_000)[1], 123)
            (path.parent / "other.json").touch()
            with self.assertRaisesRegex(ValueError, "--trace"):
                resolve_trace(path.parent, None, 600_000)
        with self.assertRaisesRegex(ValueError, "one or two"):
            Spec(0, windows=3)

    def test_missing_native_tail_is_not_a_normalized_record(self):
        row = dict(timestamp=0, input_length=257, request_id="a", input_block_hash_ids=[1])
        with TemporaryDirectory() as folder:
            path = Path(folder) / "example.jsonl"
            path.write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, "line 1"):
                read_windows(path, Spec(0))

    def test_fractional_second_window_boundary(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "example.jsonl"
            for at, expected in ((0.3, 300), (math.nextafter(0.3, 0), 200)):
                path.write_text(json.dumps(dict(timestamp=at)))
                self.assertEqual(resolve_trace(path, None, 100)[1], expected)

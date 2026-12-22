"""Public experiment invariants for the timing inputs and reported comparisons."""
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from simulator import matrix
from simulator.frontier.time import MIXED, timing_metadata
from tools.demo import write_timing
from . import report
from .plot import coordinates, pareto


class ComparisonTests(unittest.TestCase):
    def test_comparison_sets(self):
        self.assertEqual(set(matrix.ROUTES), set(report.ROUTES))
        self.assertEqual(set(matrix.ENGINES), set(report.ENGINES))
        for name, count in (("W1", 56), ("W2", 36)):
            engines = [e for e in report.ENGINES.values() if name == "W1" or e != "Stage"]
            cells = dict.fromkeys(product(report.ROUTES.values(), engines))
            sweep = report.Sweep(name, [7], engines, "demo", cells, {})
            self.assertEqual(len(sweep.ranked), count)

    def test_ties_and_exclusions(self):
        cells = {("Cache", engine): {"ttft_p90_ms": value}
                 for engine, value in [("Cache", 20), ("Fixed", 20), ("Length", 30), ("PD", 10)]}
        sweep = report.Sweep("W1", [7], [], "demo", cells, {})
        self.assertEqual(report.ranking(sweep, cells, "ttft_p90_ms"),
                         {("Cache", "Cache"): 1, ("Cache", "Fixed"): 1, ("Cache", "Length"): 3})
        self.assertEqual(pareto({"a": (1, 3), "b": (1, 3), "c": (2, 2), "d": (2, 3)}),
                         {"a", "b", "c"})

    def test_missing_length_group(self):
        pair = ("Length", "Cache")
        bands = {band: {pair: {"ttft_p90_ms": ms}} for band, ms in (("short", 1), ("long", None))}
        with self.assertRaisesRegex(ValueError, "both short"):
            coordinates(report.Sweep("W2", [7], [], "demo", {pair: {}}, bands))

    def test_mixed_table_provenance(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            write_timing(directory)
            self.assertEqual(timing_metadata(directory)["frontier_commit"], "demo")
            path = directory / MIXED
            table = json.loads(path.read_text(encoding="utf-8"))
            del table["wall_grid_sha256"]
            path.write_text(json.dumps(table), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "does not match"):
                timing_metadata(directory)

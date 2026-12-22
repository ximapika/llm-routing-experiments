"""Check the public aggregates, including the absence of replay metadata."""
import csv
from itertools import chain
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .matrix import SEEDS
from .plot import coordinates, pareto
from .report import BAND_FIELDS, BANDS, METRICS, read_results, write_report

PUBLISHED = Path(__file__).resolve().parents[1] / "published"


class PublishedTests(unittest.TestCase):
    def test_only_aggregate_fields(self):
        for name in ("W1", "W2"):
            with self.subTest(name=name):
                path = PUBLISHED / name.lower() / "metrics.json"
                data = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(set(data), {"workload", "frontier_commit", "seeds",
                                             "traffic", "batching", "runs"})
                self.assertRegex(data["frontier_commit"], r"^[a-f0-9]{40}$")
                self.assertEqual(data["seeds"], list(SEEDS))
                keys = {"seed", "traffic", "batching", "metrics"}
                metrics = set(chain(*METRICS[name].values()))
                if name == "W2":
                    keys.add("by_input")
                for run in data["runs"]:
                    self.assertEqual(set(run), keys)
                    self.assertEqual(set(run["metrics"]), metrics)
                    if name == "W2":
                        self.assertEqual(set(run["by_input"]), set(BANDS))
                        for band in run["by_input"].values():
                            self.assertEqual(set(band), set(BAND_FIELDS))
                # Reading also checks policy IDs, paired seeds and finite numbers.
                read_results(path, name)

    def test_reports_and_scatter_coordinates(self):
        for name in ("W1", "W2"):
            directory = PUBLISHED / name.lower()
            sweep = read_results(directory / "metrics.json", name)
            with self.subTest(name=name), TemporaryDirectory() as tmp:
                write_report(sweep, Path(tmp))
                for filename in Path(tmp).iterdir():
                    self.assertEqual(filename.read_text(encoding="utf-8"),
                                     (directory / filename.name).read_text(encoding="utf-8"))
                points = coordinates(sweep)
                with (directory / "latency_p90.csv").open(encoding="utf-8") as f:
                    rows = list(csv.reader(f))[1:]
                self.assertEqual(len(rows), len(points))
                self.assertEqual({(r, e): (float(x), float(y)) for r, e, x, y, *_ in rows}, points)
                self.assertEqual({(r, e) for r, e, _, _, flag, _ in rows if flag == "True"},
                                 pareto(points))

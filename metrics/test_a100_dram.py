"""Check the published W1 DRAM comparisons against individual runs and the 1 TiB matrix."""
import csv
import json
import unittest
from collections import Counter
from pathlib import Path
from statistics import fmean, median

from metrics.report import ENGINES, ROUTES
from simulator.constants import KV_BYTES, PAGE


ROOT = Path(__file__).resolve().parents[1] / "results/a100/single-window"
DRAM = ROOT / "w1-kv80-dram"


def read(name):
    with (DRAM / name).open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


class W1DramTests(unittest.TestCase):
    def test_paired_runs(self):
        baseline = json.loads((ROOT / "w1-kv80/metrics.json").read_text())["runs"]
        base = {(ROUTES[r["traffic"]], ENGINES[r["batching"]], r["seed"]): r for r in baseline}
        runs = {}
        for r in read("runs.csv"):
            gb = int(r["dram_gib"])
            key = r["service"], r["engine"], r["sample"] + "/" + r["seed"]
            self.assertNotIn((gb, key), runs)
            runs[gb, key] = r
            self.assertEqual(int(r["cache_tokens"]), 322816 + gb * 2**30 // (PAGE * KV_BYTES) * PAGE)
            if gb == 1024:
                self.assertEqual(int(r["gpu_over"]), base[key]["windows_above_gpu"])
                common = base[key]["metrics"].keys() & r.keys()
                self.assertEqual(len(common), 11)
                for field in common:
                    self.assertEqual(float(r[field]), base[key]["metrics"][field])
        self.assertEqual(Counter(g for g, _ in runs), {1024: 749, 512: 749, 768: 200})
        for name, count, pairs in (("summary.csv", 9, 100), ("by_sample.csv", 90, 10),
                                   ("sample0-seed7.csv", 56, 1)):
            rows = read(name)
            self.assertEqual(len(rows), count)
            covered = set()
            for row in rows:
                gb = int(row["dram_gib"])
                pair = row["service"], row["engine"]
                ids = [k for g, k in runs if g == gb and k[:2] == pair
                       and (pairs != 1 or k[2] == "0/7")
                       and (pairs != 10 or k[2].split("/")[0] == row["sample"])]
                self.assertEqual(len(ids), pairs)
                self.assertEqual(int(row["n"]), pairs)
                covered.update((gb, k) for k in ids)
                for field in runs[gb, ids[0]]:
                    if field + "_diff" not in row:
                        continue
                    old = [float(runs[1024, k][field]) for k in ids]
                    new = [float(runs[gb, k][field]) for k in ids]
                    self.assertEqual(float(row[field + "_1t"]), fmean(old))
                    self.assertEqual(float(row[field]), fmean(new))
                    self.assertEqual(float(row[field + "_diff"]), fmean(new) - fmean(old))
                    if field + "_median_diff" in row:
                        self.assertEqual(float(row[field + "_median_diff"]),
                                         median(b - a for a, b in zip(old, new)))
            self.assertEqual(len(covered), count * pairs)

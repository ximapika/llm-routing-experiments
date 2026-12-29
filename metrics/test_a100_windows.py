"""Offline checks for the paired A100 W1 512 GiB window snapshots."""
import csv
import unittest
from collections import defaultdict
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1] / "results/a100/single-window/w1-kv80-15min"
CLOCKS = ("10:30–10:50", "10:30–10:45", "10:35–10:50")
LATENCY = ("ttft_p90_ms", "tpot_p90_ms")


def read(path):
    with (ROOT / path).open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def pair(row):
    return row["service"], row["engine"]


def key(row):
    return pair(row), int(row["sample"]), int(row["seed"])


class W1WindowTests(unittest.TestCase):
    def test_matched_windows(self):
        baseline = {key(r): r for r in read("../w1-kv80-dram/runs.csv") if r["dram_gib"] == "512"}
        self.assertEqual(len(baseline), 749)
        original = {}
        for folder in ("early", "late"):
            loads = {(r["minutes"], r["sample"]): r for r in read(folder + "/windows.csv")}
            self.assertEqual(len(loads), 20)
            rows = read(folder + "/runs.csv")
            self.assertEqual(len(rows), 1498)
            for minutes in ("20", "15"):
                runs = {key(r): r for r in rows if r["minutes"] == minutes}
                self.assertEqual(runs.keys(), baseline.keys())
                if minutes == "20":
                    if original:
                        self.assertEqual(runs, original)
                    original = runs
                for k, r in runs.items():
                    self.assertEqual(r["dram_gib"], "512")
                    load = loads[minutes, r["sample"]]
                    self.assertEqual((r["scored"], r["requests"]), (load["scored"], load["requests"]))
                    self.assertEqual(float(r["gpu_over"]), float(r["peak_pinned_tokens"]) > 322816)
                    self.assertAlmostEqual(float(r["elapsed_s"]), 60 * int(minutes) + float(r["drain_s"]))
                    if minutes == "20":
                        for field in baseline[k].keys() & r.keys():
                            self.assertEqual(r[field], baseline[k][field], (field, k))
                for file, nrow, nseed in (("summary", 7, 100), ("by_sample", 70, 10), ("sample0-seed7", 56, 1)):
                    summary = read(f"{folder}/{file}.csv")
                    self.assertEqual(len(summary), nrow)
                    for item in summary:
                        group = [r for (policy, sample, seed), r in runs.items() if policy == pair(item)
                                 and (nseed != 1 or (sample, seed) == (0, 7))
                                 and (nseed != 10 or sample == int(item["sample"]))]
                        self.assertEqual(len(group), nseed)
                        for field in (*LATENCY, "kv_reuse_pct", "gpu_over", "elapsed_s", "slo_pct", "drain_s"):
                            self.assertAlmostEqual(float(item[field + "_" + minutes]),
                                                   fmean(float(r[field]) for r in group))

    def test_rank_and_duration(self):
        groups = defaultdict(dict)
        for row in read("comparison.csv"):
            group = groups[row["beijing"], row["scope"]]
            self.assertNotIn(pair(row), group)
            group[pair(row)] = row
        self.assertEqual(len(groups), 6)
        for clock, folder, minutes, hours in zip(CLOCKS, ("early", "early", "late"), ("20", "15", "15"),
                                                 (23.07, 19.55, 17.90)):
            for scope, file, size in (("7x100", "summary", 7), ("56x1", "sample0-seed7", 56)):
                data = groups[clock, scope]
                self.assertEqual(len(data), size)
                src = read(f"{folder}/{file}.csv")
                points = {pair(r): tuple(float(r[f + "_" + minutes]) for f in LATENCY) for r in src}
                self.assertEqual(data.keys(), points.keys())
                for policy, (x, y) in points.items():
                    row = data[policy]
                    self.assertEqual(tuple(float(row[f]) for f in LATENCY), (x, y))
                    dominated = any(a <= x and b <= y and (a < x or b < y) for a, b in points.values())
                    self.assertEqual(row["pareto"], str(not dominated))
                for i, field in enumerate(("ttft_rank", "tpot_rank")):
                    self.assertEqual(sorted(data, key=lambda k: int(data[k][field])),
                                     sorted(points, key=lambda k: points[k][i]))
                if scope == "56x1":
                    elapsed = sum(float(r["elapsed_s_" + minutes]) for r in src)
                    self.assertEqual(round(elapsed / 3600, 2), hours)

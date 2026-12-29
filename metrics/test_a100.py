"""Offline checks for the two A100 publications and their original-precision plots."""
import csv
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from metrics.plot import coordinates, pareto
from metrics.report import read_results
from simulator.efficiency import dense_peak
from simulator.matrix import SEEDS
from tools.a100_report import RESULTS, rebuild, write_tables


def rows(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


class A100ResultsTests(unittest.TestCase):
    def test_w1_kv80_full_matrix(self):
        base = RESULTS / "single-window"
        src = base / "w1-kv80"
        data = json.loads((src / "metrics.json").read_bytes())
        self.assertEqual((data["rate"], data["sample_fraction"], data["candidates"]), (1, .8, 16))
        self.assertEqual((data["window_ms"], data["warmup_ms"]), (1200000, 120000))
        self.assertTrue(data["multi_prefill"])
        self.assertFalse(data["interpolation"])
        self.assertEqual(data["seeds"], [f"{i}/{seed}" for i in range(10) for seed in SEEDS])
        self.assertEqual(len(data["runs"]), 8800)
        for sample in data["samples"]:
            self.assertEqual((sample["requests"], sample["warmup"], sample["scored"]), (4846, 486, 4360))
        for run in data["runs"]:
            self.assertEqual(run["windows_above_gpu"], int(run["peak_pinned_tokens"] > 322816))
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "w1-kv80"
            out.mkdir()
            (out.parent / "w1").mkdir()
            shutil.copyfile(base / "w1/metrics.json", out.parent / "w1/metrics.json")
            for file in ("metrics.json", "report.md"):
                shutil.copyfile(src / file, out / file)
            write_tables(out, "W1")
            for file in ("summary.csv", "matrices.csv", "report.md", "by_sample.csv", "sampling.csv", "vs_rate.csv"):
                self.assertEqual((out / file).read_bytes(), (src / file).read_bytes(), file)
        summary = rows(src / "summary.csv")
        self.assertEqual(len(summary), 88)
        self.assertEqual(len(rows(src / "by_sample.csv")), 880)
        self.assertEqual(len(rows(src / "vs_rate.csv")), 88)
        points = coordinates(read_results(src / "metrics.json", "W1"))
        self.assertEqual(len(points), 56)
        plot_rows = rows(src / "latency_p90.csv")
        self.assertEqual({(r["routing"], r["engine"]): (float(r["ttft_p90_s"]), float(r["tpot_p90_ms_per_token"]))
                          for r in plot_rows}, points)
        self.assertEqual({(r["routing"], r["engine"]) for r in plot_rows if r["pareto"] == "True"}, pareto(points))
        pilot = {r["routing"]: r for r in rows(base / "w1/sampling_check.csv")
                 if r["method"] == "sampled" and r["sample"] == "all"}
        for route, ref in pilot.items():
            r = next(r for r in summary if (r["routing"], r["engine"]) == (route, "Cache"))
            self.assertEqual(r["windows_above_gpu"], ref["over_gpu"])
            for field in ("ttft_p90_ms", "tpot_p90_ms", "kv_reuse_pct", "peak_pinned_tokens"):
                self.assertEqual(r[field], ref[field])

    def test_single_window(self):
        for name, trials, total, scored, rate in (("W1", 880, 6057, 5449, .8),
                                                   ("W2", 8000, 3403, 3044, 1)):
            src = RESULTS / "single-window" / name.lower()
            with self.subTest(workload=name), TemporaryDirectory() as tmp:
                dest = Path(tmp)
                data = json.loads((src / "metrics.json").read_bytes())
                self.assertEqual((data["window_count"], data["requests"], data["scored"]),
                                 (1, total, scored))
                self.assertEqual((data["window_ms"], data["warmup_ms"]), (1200000/rate, 120000/rate))
                self.assertTrue(data["multi_prefill"])
                self.assertFalse(data["interpolation"])
                self.assertEqual(len(data["runs"]), trials)
                for r in data["runs"]:
                    self.assertEqual(r["windows_above_gpu"], int(r["peak_pinned_tokens"] > 322816))
                    if name == "W2":
                        self.assertEqual(sum(b["n"] for b in r["by_input"].values()), scored)
                for file in ("metrics.json", "report.md"):
                    shutil.copyfile(src / file, dest / file)
                write_tables(dest, name)
                for file in ("report.md", "summary.csv", "matrices.csv"):
                    self.assertEqual((dest / file).read_bytes(), (src / file).read_bytes())
                points = coordinates(read_results(src / "metrics.json"))
                front = {(r["routing"], r["engine"]) for r in rows(src / "latency_p90.csv")
                         if r["pareto"] == "True"}
                self.assertEqual(front, pareto(points))

    def test_regenerate(self):
        for workload, expected in (("W1", 56), ("W2", 36)):
            src = RESULTS / workload.lower()
            with self.subTest(workload), TemporaryDirectory() as tmp:
                out = Path(tmp)
                for file in ("metrics.json", "report.md"):
                    shutil.copyfile(src / file, out / file)
                rebuild(out, workload)
                files = ["summary.csv", "matrices.csv", "report.md"]
                if workload == "W2":
                    files.append("by_length.csv")
                for file in files:
                    self.assertEqual((out / file).read_bytes(), (src / file).read_bytes(), file)
                points = coordinates(read_results(out / "metrics.json", workload))
                self.assertEqual(len(points), expected)
                with (src / "latency_p90.csv").open() as f:
                    records = list(csv.reader(f))[1:]
                self.assertEqual(len(records), expected)
                self.assertEqual({(r, e): (float(x), float(y)) for r, e, x, y, *_ in records}, points)
                front = pareto(points)
                self.assertEqual({(r, e) for r, e, _, _, best, _ in records if best == "True"}, front)
                self.assertTrue(front <= {(r, e) for r, e, *_, detail in records if detail == "True"})

    def test_pressure_and_capacity(self):
        for name, rate, denominator, engines in (("w1", .8, None, 4), ("w2", 1, 41, 2)):
            folder = RESULTS / name
            d = json.loads((folder / "metrics.json").read_bytes())
            self.assertEqual((d["mode"], d["gpu"], d["gpu_kv_tokens"]), ("e3", "A100", 322816))
            self.assertEqual((d["rate"], d["sample_denominator"]), (rate, denominator))
            self.assertEqual((d["window_ms"], d["warmup_ms"]), (600000 / rate, 120000 / rate))
            self.assertEqual((d["services"], d["engines_per_service"]), (12 // engines, engines))
            self.assertEqual(d["seeds"], list(SEEDS) if name == "w1" else
                             [f"{sample}/{seed}" for sample in range(10) for seed in SEEDS])
            indexed = {(r["routing"], r["engine"]): r for r in rows(folder / "summary.csv")}
            self.assertEqual(len(indexed), 88 if name == "w1" else 80)
            if name == "w1":
                best = min((r for r in indexed.values() if r["comparable"] == "True"),
                           key=lambda r: float(r["ttft_p90_ms"]))
                self.assertEqual(best, indexed["Cache", "Cache"])
                self.assertEqual((best["windows_above_gpu"], best["peak_pinned_tokens"]), ("2", "362496"))
            else:
                self.assertEqual(max(int(r["peak_pinned_tokens"]) for r in indexed.values()), 163616)
                self.assertTrue(all(r["windows_above_gpu"] == "0" for r in indexed.values()))
                samples = rows(folder / "sampling.csv")
                self.assertEqual([int(r["seed"]) for r in samples], list(range(10)))
                self.assertTrue(all(r["scored"] == "2697" and r["denominator"] == "41" for r in samples))
                for run in d["runs"]:
                    sample = samples[int(run["seed"].split("/")[0])]
                    for band, values in run["by_input"].items():
                        self.assertEqual(int(sample[band]), values["n"])

    def test_gpu_peak(self):
        for gpu, peak in (("A100", 312), ("H200", 989.5), ("H20", 148)):
            self.assertEqual(dense_peak({"gpu": gpu}), peak)

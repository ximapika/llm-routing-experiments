"""Check the paired design independently of workload and timing files."""
from argparse import ArgumentParser
import csv
from dataclasses import asdict
import json
from pathlib import Path
from unittest import TestCase

from simulator.matrix import CONFIG
from simulator.modes import MODES, add_options, scenarios
from .report import read_results, ranking
from .revision import check_modes, rates


def cases(*flags):
    parser = ArgumentParser()
    parser.add_argument("--output", default=Path("out"))
    add_options(parser)
    return scenarios(parser.parse_args(flags), CONFIG)


class RevisionTests(TestCase):
    def test_native_batch_is_an_engine_setting(self):
        from simulator.constants import DRAM_PAGES, PAGE
        with self.assertRaisesRegex(ValueError, "a100-fit-work"):
            cases("--multi-prefill")
        common = ("--mode", "e3", "--a100-fit-work", "fit")
        serial = cases(*common)[0][1]
        batched = cases(*common, "--multi-prefill")[0][1]
        self.assertEqual(asdict(batched), dict(asdict(serial), multi_prefill=True))
        self.assertEqual(batched.token_limit, 322816)
        self.assertEqual(batched.cache_tokens, 322816 + DRAM_PAGES * PAGE)

    def test_modes_and_output(self):
        self.assertEqual(cases(), [("legacy", CONFIG, Path("out"))])
        modes = cases("--mode", "all", "--service-order", "1", "1", "2")
        self.assertEqual([(m, cfg.policy.estimated, cfg.policy.reported) for m, cfg, _ in modes],
                         [("e0", False, False), ("e1", True, False),
                          ("e2", False, True), ("e3", True, True)])
        previous = None
        for mode, cfg, path in modes:
            self.assertEqual(path, Path("out") / mode)
            self.assertEqual(cfg.policy.service_order, (1., 1., 2.))
            self.assertEqual((cfg.policy.cache_hit_weight, cfg.policy.prefix_match_weight), (10., 20.))
            data = dict(mode=mode, config=asdict(cfg), windows=[1, 2])
            previous = check_modes(data, mode, previous)
            with self.assertRaises(ValueError):
                check_modes(dict(data, windows=[2, 3]), mode, previous)

    def test_invalid_arguments(self):
        for flags in (("--report-ms", "10"), ("--mode", "e0", "--service-order", "1"),
                      ("--mode", "e1", "--prefix-ttl-ms", "0"),
                      ("--mode", "e3", "--report-delay-ms", "-1"),
                      ("--mode", "all", "--extension-e", "110")):
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                cases(*flags)

    def test_error_denominators(self):
        row = rates(dict(load_n=20, load_ae=1., steals=2, service_n=20, service_hit_ae=2.,
                         service_predicted=4, service_false=1, engine_n=0, engine_predicted=0))
        self.assertEqual(row["load_mae_pp"], 5.)
        self.assertEqual(row["service_mae_pp"], 10.)
        self.assertEqual(row["service_false_pct"], 25.)
        self.assertIsNone(row["engine_mae_pp"])
        self.assertIsNone(row["engine_false_pct"])

    def test_public_comparison(self):
        results = Path(__file__).resolve().parents[1] / "results"
        for name in ("w1", "w2"):
            base = read_results(results / name / "metrics.json")
            folder = results / "revision" / name
            with (folder / "comparison.csv").open(encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), len(base.pooled) * len(MODES))
            for mode in MODES:
                path = folder / mode / "metrics.json"
                data = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(set(data), {"workload", "frontier_commit", "seeds", "traffic", "batching", "runs"})
                sweep = read_results(path, name.upper())
                self.assertEqual(sweep.seeds, base.seeds)
                self.assertEqual(sweep.timing, base.timing)
                key = ("Weighted", "Fixed")
                self.assertEqual(sweep.pooled[key], base.pooled[key])
                rank = ranking(sweep, sweep.pooled, "ttft_p90_ms")
                index = {(r["routing"], r["engine"]): r for r in rows if r["mode"] == mode}
                self.assertEqual(set(index), set(sweep.pooled))
                for pair, metrics in sweep.pooled.items():
                    row = index[pair]
                    self.assertEqual(row["rank"], str(rank.get(pair, "")))
                    self.assertEqual(float(row["ttft_p90_ms"]), metrics["ttft_p90_ms"])
                    self.assertAlmostEqual(float(row["delta_legacy_ms"]),
                                           metrics["ttft_p90_ms"] - base.pooled[pair]["ttft_p90_ms"])
                    if mode in ("e0", "e1"):
                        self.assertEqual(float(row["load_mae_pp"]), 0.)
                    if mode in ("e0", "e2"):
                        for k in ("service_mae_pp", "engine_mae_pp"):
                            self.assertEqual(float(row[k] or 0), 0.)

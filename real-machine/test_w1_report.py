"""CPU-only checks of W1 sample 5 / seed 7 pairing and scoring."""
import csv
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import w1_report as report


def job(rid, at, first, finish, n, *, lag=0, reused=0):
    return dict(request_id=rid, planned_ms=at, arrival=at+lag, admitted=at+lag,
                prefill_start=at+lag, first=first, finish=finish, generated=n,
                input_tokens=64, output_tokens=n, reused=reused)


CACHE = ("cache_aware", "cache-aware-batching")
FIXED = ("weighted", "fixed-continuous-batching")
CONFIG = dict(token_limit=322816, cache_tokens=1750656, engines_per_service=4,
              multi_prefill=True, request_limit=32, slo_ttft_ms=2000, slo_tpot_ms=100,
              policy=dict(weights=[1,1,1]))


class W1ReportTest(unittest.TestCase):
    def setUp(self):
        # Warmup arrival finishes in the scoring interval. The one-token response
        # counts in the joint SLO. Completion at the right edge is excluded.
        self.jobs = [job("warm",119999,120004,120009,2,lag=3),
                     job("one",120000,122000,122000,1,lag=50,reused=16),
                     job("edge",899000,899800,900000,3),
                     job("late",899990,900010,900111,2,reused=32)]
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)

    def trial(self, pair=CACHE, **fields):
        route,batching = pair
        path = self.directory / f"{report.ROUTES[route]}-{report.ENGINES[batching]}" / "w0.json"
        path.parent.mkdir(exist_ok=True)
        doc = dict(traffic=route, batching=batching, seed=7, sample=5, window=0, epoch=int(pair==FIXED),
                   stats={"multi_prefill":3}, peak={"1-2":.93}, config=CONFIG,
                   host_gib=512, offset_ms=300000, warmup_ms=120000, end_ms=900000,
                   package=report.PACKAGE_SHA256, mask=report.MASK_SHA256, jobs=self.jobs)
        doc.update(fields)
        path.write_text(json.dumps(doc))
        return path

    def test_late_completions_and_boundaries(self):
        m = report.summarize(self.jobs)
        self.assertEqual((m["requests"],m["tpot_samples"],m["completed"]), (3,2,2))
        self.assertEqual(m["ttft_p90_ms"],2000)
        self.assertEqual(m["received_ttft_p90_ms"],1950)
        self.assertEqual(m["tpot_p90_ms"],101)
        self.assertEqual(m["late_max_ms"],50)
        self.assertEqual(m["output_tokens_s"],3/780)
        self.assertEqual(m["completed_rps"],2/780)
        self.assertEqual(m["slo_pct"],200/3)
        self.assertEqual(m["tpot_pass_pct"],50)
        self.assertEqual(m["drain_ms"],111)
        self.assertEqual(m["kv_reuse_pct"],25)

    def test_reject_invalid_results(self):
        for field,value in (("generated",0),("finish",0),("planned_ms",900000)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                report.summarize([dict(self.jobs[-1],**{field:value})])
        with self.assertRaises(ValueError):
            report.summarize(self.jobs*2)

    def test_stale_or_incomplete_trial_never_counted(self):
        for fields in (dict(seed=17), dict(sample=0), dict(host_gib=1024), dict(offset_ms=0),
                       dict(config=dict(CONFIG, cache_tokens=3178512)), dict(mask="old"),
                       dict(end_ms=1200000), dict(warmup_ms=150000), dict(jobs=self.jobs[:-1])):
            self.trial(**fields)
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                report.compare_rows(self.directory,{CACHE: {}})

    @unittest.skipUnless(report.REFERENCE.exists(),"Published W1 512 GiB archive unavailable")
    def test_official_sample_pairing(self):
        refs = report.reference(report.REFERENCE)
        self.assertEqual(len(refs),56)
        self.assertEqual(report.COHORT,(3585,3137,86112902,75140212,744576))
        self.assertEqual(refs[CACHE]["tpot_samples"],3132)
        self.assertAlmostEqual(refs[CACHE]["ttft_p90_ms"],1889.495,places=3)
        self.assertAlmostEqual(refs[CACHE]["tpot_p90_ms"],40.324735,places=6)
        self.assertAlmostEqual(refs[CACHE]["drain_ms"],154816.5112,places=4)
        self.assertEqual(refs[CACHE]["above_gpu_checks"],0)
        self.assertGreater(refs[FIXED]["above_gpu_checks"],0)

    @unittest.skipUnless(report.REFERENCE.exists(),"Published W1 512 GiB archive unavailable")
    def test_incomplete_reference(self):
        with gzip.open(report.REFERENCE) as f:
            data = json.load(f)
        paired = next(r for r in data["runs"] if r["sample"]==5)
        paired["seed"] = 17
        path = self.directory/"incorrect.json.gz"
        with gzip.open(path,"wt") as f:
            json.dump(data,f)
        with self.assertRaisesRegex(ValueError,"56 paired"):
            report.reference(path)

    @patch.object(report,"COHORT",(4,3,256,192,8))
    def test_incremental_report_and_watch_final_window(self):
        values = dict(tpot_samples=2, ttft_p90_ms=2200, tpot_p90_ms=100, kv_reuse_pct=45,
                      completed_rps=3, output_tokens_s=42, slo_pct=90, multi_prefill_all=5,
                      above_gpu_checks=0, drain_ms=1234, queue_p90_ms=150, prefill_p90_ms=2050)
        refs = {CACHE:values, FIXED:dict(values,ttft_p90_ms=1500,tpot_p90_ms=50)}
        path = self.trial()
        (path.parent/"w1.json").write_text("{}")
        report.publish(self.directory,refs)
        page = self.directory/"report.md"
        self.assertIn("1/56",page.read_text())
        first, = report.compare_rows(self.directory, refs)
        self.assertEqual(first["sim7_global_rank_ttft_p90_ms"],2)
        self.assertEqual(first["sim7_rank_ttft_p90_ms"],1)
        self.assertAlmostEqual(first["error_pct_ttft_p90_ms"],10)
        self.assertEqual(first["peak_gpu_kv_pct"],93)
        self.assertFalse(any(k.startswith("sim_mean") for k in first))
        self.trial(FIXED,jobs=[self.jobs[0],job("one",120000,123000,123000,1),*self.jobs[2:]])
        (self.directory/"stop").touch()
        args = ["w1_report.py",str(self.directory),"--reference","custom.gz",
                "--watch-job",str(self.directory)]
        with patch("sys.argv",args), patch.object(report,"reference",return_value=refs) as read:
            report.main()
            read.assert_called_once_with(Path("custom.gz"))
        with (self.directory/"summary.csv").open() as f:
            cache,fixed = csv.DictReader(f)
        self.assertEqual((cache["routing"],fixed["routing"]),("Cache","Weighted"))
        self.assertEqual((cache["rank_ttft_p90_ms"],cache["sim7_rank_ttft_p90_ms"]),("1","2"))
        self.assertEqual((cache["rank_tpot_p90_ms"],fixed["rank_tpot_p90_ms"]),("1","1"))
        text = page.read_text()
        for snippet in ("2/56", "0/1 (0.0%)", "TTFT P90 | -33.33%", "KV 复用率 | +8.33",
                        "(cache_audit.csv)", "(summary.csv)", "排队 P90 | 预填 P90",
                        "0.050 / 0.150 | 1.950 / 2.050"):
            self.assertIn(snippet,text)
        self.assertNotIn("均值",text)
        self.assertNotIn("w1s/",text)


if __name__ == "__main__":
    unittest.main()

"""CPU-only checks of the live W2 paired report, without retaining private input."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import w2_report as report


def job(rid, at, n, delay, *, lag=0, wait=0, reused=0):
    return dict(request_id=rid, planned_ms=at, arrival=at+lag, admitted=at+lag,
                prefill_start=at+lag+wait, first=at+delay, finish=at+delay,
                generated=1, output_tokens=1, input_tokens=n, reused=reused)


class W2ReportTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.refs = report.reference(report.REFERENCE)

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.jobs = [job("warmup", 119999, 400, 1),
                     job("short", 120000, 2048, 2000, lag=7, wait=13, reused=128),
                     job("mid1", 130000, 2049, 2100, reused=256),
                     job("mid2", 899000, 32767, 1000),
                     job("long", 899999, 32768, 3000, reused=1024)]
        for name, value in (("COHORT", (5, 4, 70032, 69632, 5)), ("EXPECTED_BANDS", (1, 2, 1))):
            mock = patch.object(report, name, value)
            mock.start()
            self.addCleanup(mock.stop)

    def test_eligibility_band_boundaries_and_throughput(self):
        m = report.summarize(self.jobs)
        self.assertEqual((m["requests"], m["completed"]), (4, 3))
        self.assertEqual((m["short_requests"], m["middle_requests"], m["long_requests"]), (1, 2, 1))
        self.assertEqual(m["short_ttft_p90_ms"], 2000)
        self.assertEqual(m["short_queue_p90_ms"], 20)
        self.assertEqual(m["short_prefill_p90_ms"], 1980)
        self.assertEqual(m["middle_ttft_p90_ms"], 2100)
        self.assertEqual(m["ttft_p90_ms"], 3000)
        self.assertEqual(m["ttft_pass_pct"], 50)
        self.assertEqual(m["short_ttft_pass_pct"], 100)
        self.assertEqual(m["kv_reuse_pct"], 100 * (128 + 256 + 1024) / 69632)
        self.assertEqual(m["completed_rps"], 3/780)
        self.assertEqual(m["input_tokens_s"], (400 + 2048 + 2049)/780)
        self.assertEqual(m["drain_ms"], 2999)
        self.assertEqual(m["late_p99_ms"], 7)

    def test_invalid_prefill(self):
        for fields in (dict(generated=2, output_tokens=2), dict(finish=123000),
                       dict(planned_ms=900000), dict(reused=2048), dict(prefill_start=None)):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                report.summarize([dict(self.jobs[1], **fields)])
        with self.assertRaises(ValueError):
            report.summarize(self.jobs*2)

    def test_paired_reference(self):
        self.assertEqual(len(self.refs), 36)
        self.assertNotIn(("User", "Dynamic"), self.refs)
        self.assertNotIn(("Cache", "PD"), self.refs)
        winners = [min(self.refs, key=lambda p: self.refs[p][m]) for m in report.METRICS]
        self.assertEqual(winners, [("Length", "Dynamic"), ("Length", "Dynamic"),
                                   ("Length", "Fixed"), ("Cache", "Batch")])
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            report.reference(report.REFERENCE.with_name("sample5-seed67.csv"))
        with report.REFERENCE.open() as f:
            lines = f.readlines()
        path = self.directory/"incomplete.csv"
        path.write_text("".join(lines[:1]+lines[2:]))
        with self.assertRaisesRegex(ValueError, "36 paired"):
            report.reference(path)

    def trial(self, route="length_aware", epoch=0, **changes):
        cfg = dict(token_limit=322816, cache_tokens=1750656, engines_per_service=2,
                   request_limit=32, multi_prefill=True, slo_ttft_ms=2000,
                   policy=dict(weights=[1]*6, revised=True, reported=True, estimated=True,
                               length_split=24576, length_affinity_weight=5,
                               report_ms=1000, report_delay_ms=0, prefix_ttl_ms=900000))
        doc = dict(workload="w2", traffic=route, batching="dynamic-continuous-batching",
                   window=0, epoch=epoch, seed=17, sample=7, warmup_ms=120000,
                   end_ms=900000, offset_ms=0, host_gib=512, package=report.PACKAGE_SHA256,
                   mask=report.MASK_SHA256, config=cfg, stats=dict(finished=5, outputs=5),
                   peak={"0-0": .85}, jobs=self.jobs)
        doc.update(changes)
        folder = self.directory/(report.ROUTES[route]+"-"+report.ENGINES[doc["batching"]])
        folder.mkdir(exist_ok=True)
        (folder/"w0.json").write_text(json.dumps(doc))

    def test_reject_stale_runs_and_nonpaired_metadata(self):
        for fields in (dict(seed=7), dict(sample=5), dict(workload="w1"), dict(host_gib=1024),
                       dict(jobs=self.jobs[:-1]), dict(mask="bad"), dict(offset_ms=300000),
                       dict(stats=dict(finished=4, outputs=5)), dict(config={})):
            self.trial(**fields)
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                report.compare_rows(self.directory, self.refs)

    def test_length26_paired_report(self):
        from w2_controller import order
        labels = [p for p in order() if p.startswith("Length-")]
        self.assertEqual(report.LENGTH26_EPOCHS,
                         {tuple(p.split("-")): 36+i for i, p in enumerate(labels)})
        self.trial(epoch=39, batching="cache-aware-batching", length_routing=report.LENGTH26)
        with patch("sys.argv", ["w2_report.py", str(self.directory), "--length26"]):
            report.main()
        with (self.directory/"summary.csv").open() as f:
            row, = csv.DictReader(f)
        self.assertEqual(row["epoch"], "39")
        self.assertEqual(row["length_routing"], "26K/36K/48K")
        self.assertAlmostEqual(float(row["sim17_long_ttft_p90_ms"]), 16458.27, delta=.01)
        page = (self.directory/"report.md").read_text()
        for snippet in ("26K/36K/48K", "独立实测", "Length × Cache", "| 缓存编号 ", "| 39 |"):
            self.assertIn(snippet, page)
        for snippet in ("1/36", "| 40 |"):
            self.assertNotIn(snippet, page)
        self.trial("cache_aware", 1)
        with self.assertRaises(ValueError):
            report.compare_rows(self.directory, report.reference(report.LENGTH26_REFERENCE), length26=True)

    def test_length26_reject_wrong_epoch_label_and_routing(self):
        refs = report.reference(report.LENGTH26_REFERENCE)
        for epoch, spec in ((0, report.LENGTH26), (38, report.LENGTH26),
                            (39, dict(report.LENGTH26, split=24576)), (39, None)):
            self.trial(epoch=epoch, batching="cache-aware-batching", length_routing=spec)
            with self.subTest(epoch=epoch, spec=spec), self.assertRaises(ValueError):
                report.compare_rows(self.directory, refs, length26=True)
            with self.assertRaises(ValueError):
                report.compare_rows(self.directory, self.refs)
        self.trial(epoch=39, batching="cache-aware-batching", length_routing=report.LENGTH26)
        (self.directory/"Length-Cache").rename(self.directory/"Length-Length")
        with self.assertRaises(ValueError):
            report.compare_rows(self.directory, refs, length26=True)

    def test_matrix26(self):
        self.trial("cache_aware", 1)
        self.trial(epoch=39, batching="cache-aware-batching", length_routing=report.LENGTH26)
        with patch("sys.argv", ["w2_report.py", str(self.directory), "--matrix26"]):
            report.main()
        with (self.directory/"summary.csv").open() as f:
            rows = {r["routing"]: r for r in csv.DictReader(f)}
        self.assertEqual(rows["Cache"]["length_routing"], "")
        self.assertEqual(rows["Length"]["length_routing"], "26K/36K/48K")
        self.assertAlmostEqual(float(rows["Length"]["sim17_long_ttft_p90_ms"]), 16458.27, delta=.01)
        page = (self.directory/"report.md").read_text()
        for snippet in ("2/36", "26K/36K/48K", "| 缓存编号 ", "| 39 |", "| 1 |"):
            self.assertIn(snippet, page)
        self.assertNotIn("独立实测", page)
        refs = report.reference(report.LENGTH26_REFERENCE)
        for changes in (dict(epoch=36), dict(epoch=1, length_routing=report.LENGTH26)):
            self.trial("cache_aware", **changes)
            with self.assertRaises(ValueError):
                report.compare_rows(self.directory, refs, matrix26=True)
        self.trial("cache_aware", 1)
        self.trial()
        with self.assertRaises(ValueError):
            report.compare_rows(self.directory, refs, matrix26=True)

    def test_incremental_and_stopped_report(self):
        self.trial("cache_aware", 1)
        report.publish(self.directory, self.refs)
        row, = report.compare_rows(self.directory, self.refs)
        self.assertEqual(row["sim17_rank_ttft_p90_ms"], 1)
        self.assertGreater(row["sim17_global_rank_ttft_p90_ms"], 1)
        self.assertAlmostEqual(row["error_pct_ttft_p90_ms"], 100*(row["sim17_ttft_p90_ms"]/3000-1))
        self.assertIn("1/36", (self.directory/"report.md").read_text())
        self.trial()
        (self.directory/"stop").touch()
        argv = ["w2_report.py", str(self.directory), "--watch-job", str(self.directory)]
        with patch("sys.argv", argv):
            report.main()
        with (self.directory/"summary.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 2)
        self.assertEqual([r["rank_ttft_p90_ms"] for r in rows], ["1", "1"])
        page = (self.directory/"report.md").read_text()
        for snippet in ("2/36", "Length × Dynamic", "Cache × Dynamic",
                        "固定 Dynamic", "排队 P90", "预填 P90", "cache_audit.csv"):
            self.assertIn(snippet, page)


if __name__ == "__main__":
    unittest.main()

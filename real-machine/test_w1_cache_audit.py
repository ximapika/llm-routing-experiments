from contextlib import redirect_stderr, redirect_stdout
import csv
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from w1_cache_audit import check, publish
from w1_input import MASK_SHA256, PACKAGE_SHA256, SAMPLE


class CacheAuditTest(unittest.TestCase):
    def test_source_must_be_local_and_already_admitted(self):
        def job(i, when, engine, n, external=0):
            return dict(request_id=i,admitted=when,service=0,engine=engine,
                        reused=n,external=external)

        paths = {"a":b"00001111", "b":b"0000", "c":b"0000", "d":b"00002222"}
        jobs = [job("a",1,0,0), job("b",2,0,16), job("c",2,1,16,16), job("d",3,0,32)]
        result = check(jobs, paths)
        self.assertEqual(result["first_hits"], 1)
        self.assertEqual(result["examples"], "c d")
        self.assertEqual(result["host_requests"], 1)

    def test_ties_and_exact_duplicate(self):
        jobs = [dict(request_id=i,admitted=10,service=0,engine=0,reused=i*16,external=0)
                for i in range(2)]
        result = check(jobs[::-1], {0:b"0000",1:b"0000"})
        self.assertEqual(result["unexplained"], 0)
        self.assertEqual(result["first_hits"], 0)

    def test_ties_cannot_self_justify(self):
        jobs = [dict(request_id=i, admitted=t, service=0, engine=0,
                     reused=n, external=n, input_tokens=273)
                for i,t,n in [(0,1,0), (1,2,256), (2,2,256), (3,3,256)]]
        paths = {0:b"0000"*17, 1:b"1111"*17, 2:b"1111"*17, 3:b"1111"*17}
        result = check(jobs, paths)
        self.assertEqual(result["examples"], "1 2")
        self.assertEqual(result["unexplained"], 2)
        self.assertEqual(check(jobs[1:3], paths)["first_hits"], 1)
        jobs[0]["admitted"] = 2
        paths[0] = paths[1]
        self.assertEqual(check(jobs[::-1], paths)["unexplained"], 0)

    def test_tied_sources_can_form_a_grounded_chain(self):
        jobs = [dict(request_id=i, admitted=0, service=0, engine=0,
                     reused=i*16, external=0) for i in (2,1,0)]
        paths = {0:b"0000", 1:b"00001111", 2:b"00001111"}
        self.assertEqual(check(jobs, paths)["unexplained"], 0)
        jobs[0]["external"] = 32  # LMCache can only restore whole 256-token chunks.
        self.assertEqual(check(jobs, paths)["unexplained"], 1)
        jobs[0].update(external=0, input_tokens=32)
        self.assertEqual(check(jobs, paths)["unexplained"], 1)

    def test_reset_and_sample_warnings_do_not_block_later_results(self):
        def result(label, epoch):
            resets = {f"{s}-{e}": dict(kind="reset", run=f"{label}/w0", epoch=epoch,
                                       window=0, running=0, tokens=0, prefills=0,
                                       prefill_tokens=0, waiting=0, gpu_kv_usage=0.)
                      for s in range(3) for e in range(4)}
            jobs = [dict(request_id="0-5", admitted=1, service=0, engine=0, reused=0, external=0)]
            return dict(epoch=epoch, window=0, mask=MASK_SHA256, sample=SAMPLE,
                        package=PACKAGE_SHA256, resets=resets, jobs=jobs)

        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            bad = result("bad", 1)
            bad.update(mask="another", sample=3)
            del bad["resets"]["0-0"]
            bad["resets"]["1-0"]["gpu_kv_usage"] = .1
            bad["resets"]["2-1"]["epoch"] = 0
            bad["resets"]["2-3"]["run"] = "other/w0"
            bad["jobs"][0]["request_id"] = "0-6"
            paths = []
            for label, payload in [("broken", {}), ("bad", bad), ("repeat", result("repeat", 1)),
                                   ("ok", result("ok", 2))]:
                path = base/label/"w0.json"
                path.parent.mkdir()
                path.write_text(json.dumps(payload))
                paths.append(path)
            with redirect_stderr(StringIO()) as err, redirect_stdout(StringIO()):
                publish(base, paths, [{"0-5":b"0000"}], [], set(), PACKAGE_SHA256)
            with (base/"cache_audit.csv").open() as f:
                rows = {r["policy"]:r for r in csv.DictReader(f)}
            self.assertIn("malformed", rows["broken"]["warning"])
            self.assertEqual(rows["bad"]["warning"], "mask sample resets cohort")
            self.assertEqual(rows["bad"]["reset_count"], "8")
            self.assertEqual(rows["repeat"]["warning"], "repeated_epoch")
            self.assertEqual(rows["ok"]["reset_count"], "12")
            self.assertEqual(rows["ok"]["warning"], "")
            self.assertEqual(err.getvalue().count("WARNING"), 3)

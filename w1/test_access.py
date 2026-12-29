"""Synthetic normalized requests and access-log envelopes for W1."""
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .workload import DEFAULT_MODEL, load_windows, resolve_trace


def event(request_id, arrival, model=DEFAULT_MODEL, output=4):
    attrs = {"x-test-requestreadytime": str(arrival), "X-Test-EUID": "u",
             "x-test-sessionid": "s", "x-test-session-affinity-bucket-id": "00042"}
    payload = {"input": {"model": model, "messages": [{"role": "user", "content": "a" * 3000}]},
               "parameters": {"tools": [{"name": "lookup"}]}}
    request = {"payload": payload, "header": {"attributes": attrs}}
    reply = {"payload": {"output": {"usage": {"prompt_tokens": "96", "completion_tokens": output}}}}
    return {"__time__": "10", "request_id": request_id, "status_code": "1000",
            "request_params": json.dumps(json.dumps(request)), "response_params": json.dumps(reply)}


class AccessTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.raw = self.folder / "input.json.gz"
        events = [event("warm", 9900), event("late", 21800), event("other", 12300, "other"),
                  event("bad", 14200, output=0), event("early", 13700)]
        with gzip.open(self.raw, "wt", encoding="utf-8") as source:
            for row in events:
                print(json.dumps(row), file=source)

    def test_origin_filter_and_equivalent_normalized_requests(self):
        path, start = resolve_trace(self.folder, None, 10000)
        self.assertEqual((path, start), (self.raw, 10000))
        windows = load_windows(path, start, 10000, 1000, windows=2)
        self.assertEqual([rows[0].request_id for rows, _ in windows], ["early", "late"])
        normalized = self.folder / "input.jsonl"
        with normalized.open("w", encoding="utf-8") as f:
            for rid, arrival in (("early", 13700), ("late", 21800)):
                print(json.dumps(dict(request_id=rid, arrival_ms=arrival, user_id="u", session_id="s",
                                      messages=[{"role": "user", "content": "a" * 3000}],
                                      input_tokens=96, output_tokens=4, affinity_bucket=42,
                                      tools=[{"name": "lookup"}])), file=f)
        self.assertEqual(resolve_trace(normalized, None, 10000)[1], 10000)
        self.assertEqual(resolve_trace(normalized, 12345, 10000)[1], 12345)
        self.assertEqual(load_windows(normalized, start, 10000, 1000, windows=2), windows)
        self.assertEqual(load_windows(normalized, start, 20000, 1000),
                         load_windows(path, start, 20000, 1000))
        with self.assertRaisesRegex(ValueError, "--trace"):
            resolve_trace(self.folder, None, 10000)

    def test_twenty_minute_replay_keeps_original_partition_start(self):
        start = 1_792_636_200_000  # 2026-10-22 10:30 UTC+8
        row = event("early", start + 121_000)
        row["__time__"] = str(start // 1000 + 3)
        with gzip.open(self.raw, "wt", encoding="utf-8") as stream:
            print(json.dumps(row), file=stream)
        self.assertEqual(resolve_trace(self.raw, None, 1_200_000)[1], start)
        self.assertEqual(resolve_trace(self.raw, start + 42, 1_200_000)[1], start + 42)

    def test_malformed_envelope_does_not_abort_mixed_model_log(self):
        expected = load_windows(self.raw, 10000, 10000, 1000)
        with gzip.open(self.raw, "at", encoding="utf-8") as stream:
            print(json.dumps({"status_code": "1000", "request_params": "not JSON"}), file=stream)
        with self.assertWarnsRegex(UserWarning, "Skipped 1 malformed"):
            self.assertEqual(load_windows(self.raw, 10000, 10000, 1000), expected)
        normalized = self.folder / "bad.jsonl"
        normalized.write_text('{"arrival_ms": 0}\ninvalid\n', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "invalid trace at line 2"):
            load_windows(normalized, 10000, 10000, 1000)

    def test_local_index_checked_against_source(self):
        items = [dict(source_line=i, request_id=rid, ready_ms=at, model=DEFAULT_MODEL,
                      status=1000, input_tokens=96, output_tokens=4)
                 for i, rid, at in ((2, "late", 21800.0), (5, "early", 13700.0))]
        path = self.folder / "index.jsonl.gz"

        def indexed(window_ms=10000):
            with gzip.open(path, "wt", encoding="utf-8") as stream:
                for item in items:
                    print(json.dumps(item), file=stream)
            return load_windows(self.raw, 10000, window_ms, 1000, index_path=path)

        self.assertEqual(indexed(), load_windows(self.raw, 10000, 10000, 1000))
        self.assertEqual(indexed(20000), load_windows(self.raw, 10000, 20000, 1000))
        items[1]["request_id"] = "different"
        with self.assertRaisesRegex(ValueError, "disagree at line 5"):
            indexed()
        items[1]["source_line"] = 6
        with self.assertRaisesRegex(ValueError, "trace ended"):
            indexed()

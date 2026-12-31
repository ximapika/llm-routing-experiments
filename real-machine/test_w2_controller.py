"""Run W2 through 12 CPU-only endpoints with the same pipe protocol as the GPU workers."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from multiprocessing import Pipe
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from cases import config, request
from protocol import send
from test_transport import Stub
import w2_controller as w2
from w2_policy import Router
from worker import serve


class W2ControllerTest(unittest.TestCase):
    def test_matrix26_preserves_other_routes_and_pilot(self):
        from w2_policy import Length263648Router
        import w2_report
        labels = w2.order()
        replays = w2.matrix26_replays(labels)
        self.assertEqual(len({epoch for epoch, _ in replays.values()}), 36)
        self.assertEqual(replays["Length-Cache"][0], 39)
        for i, label in enumerate(labels):
            epoch, replay = replays[label]
            if label.startswith("Length-"):
                self.assertIs(replay.router, Length263648Router)
                self.assertEqual(replay.length_routing, w2_report.LENGTH26)
                self.assertEqual(epoch, w2_report.LENGTH26_EPOCHS[tuple(label.split("-"))])
            else:
                self.assertIs(replay.router, Router)
                self.assertIsNone(replay.length_routing)
                self.assertEqual(epoch, i)

    def test_paired_order(self):
        labels = w2.order()
        self.assertEqual(len(labels), 36)
        self.assertEqual(len(set(labels)), 36)
        self.assertEqual(labels[:3], ["Length-Dynamic", "Cache-Dynamic", "Weighted-Dynamic"])
        self.assertTrue({"Length-Fixed", "Cache-Batch", "BinPack-Isolated"} <= set(labels[:6]))

    def test_prefill_only_and_cold_boundaries(self):
        class Bank:
            def prompt(self, rid, epoch):
                return [132000 + 2*epoch] + [123] * 511

        bank = Bank()
        rows = [request(str(i), i * .1, bank.prompt(str(i), 0), 1) for i in range(30)]
        cfg = replace(config(6, 2), token_limit=322816, cache_tokens=1750656, multi_prefill=True)
        replay = w2.controller.Replay("w2", w2.inputs, Router, w2.inputs.SEED)
        channels, peers = {}, []
        with TemporaryDirectory() as tmp, ThreadPoolExecutor(12) as pool:
            for i in range(12):
                client, server = Pipe()
                channels[divmod(i, 2)] = client
                peers.append((server, pool.submit(serve, Stub(), server, bank, prefill_only=True)))
            try:
                job = Path(tmp)/"jobs"/"test"
                control = Path(tmp)/"length26.json"
                control.write_text('["Length-Cache"]')
                for _ in range(2):
                    w2.priority_trials(job, cfg, rows, channels, w2.inputs.PACKAGE_SHA256)
                pilot = json.loads((Path(tmp)/"length26/Length-Cache/w0.json").read_text())
                self.assertGreaterEqual(pilot["epoch"], len(w2.order()))
                self.assertEqual(pilot["length_routing"], dict(
                    long_min=26624, split=36864, short_max=49152, weight=5.,
                    long_services=[1, 2, 3, 4, 5]))
                self.assertEqual(pilot["config"]["policy"]["length_split"], 24576)
                self.assertEqual(len(pilot["resets"]), 12)
                self.assertEqual(pilot["stats"]["finished"], len(rows))
                self.assertFalse((Path(tmp)/"results15/Length-Cache").exists())
                control.write_text('["Cache-Cache"]')
                with self.assertRaises(ValueError):
                    w2.priority_trials(job, cfg, rows, channels, w2.inputs.PACKAGE_SHA256)
                for i, name in enumerate(w2.order()[:2]):
                    folder = Path(tmp) / name
                    w2.controller.trial(folder, 0, i, cfg, rows, channels,
                                        w2.inputs.PACKAGE_SHA256, replay=replay)
                    result = json.loads((folder/"w0.json").read_text())
                    self.assertNotIn("length_routing", result)
                    self.assertEqual(result["workload"], "w2")
                    self.assertEqual((result["sample"], result["seed"], result["epoch"]), (7, 17, i))
                    self.assertEqual(set(result["resets"]), {f"{s}-{e}" for s, e in channels})
                    self.assertEqual(result["stats"]["finished"], len(rows))
                    self.assertEqual(result["stats"]["decode_steps"], 0)
                    self.assertEqual(result["stats"].get("mismatches", 0), 0)
                    self.assertTrue(all(j["first"] == j["finish"] and j["generated"] == 1
                                        for j in result["jobs"]))
            finally:
                for channel in channels.values():
                    send(channel, "stop")
                    channel.close()
                for peer, future in peers:
                    future.result(5)
                    peer.close()

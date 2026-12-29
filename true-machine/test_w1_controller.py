"""Check W1 dispatch, draining and durable single-run accounting without CUDA."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from multiprocessing import Pipe
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from test_transport import Stub
from cases import build, config
from protocol import send
from worker import serve
from w1_controller import order, trial


class TestW1Controller(unittest.TestCase):
    def test_order(self):
        labels = order()
        self.assertEqual(len(set(labels)),56)
        self.assertEqual(labels[:2],["Cache-Cache","Weighted-Fixed"])

    def test_progress_and_output(self):
        rows,prompts = build("burst")
        rows = [replace(r,arrival_ms=i*.1,output_tokens=i%4+1)
                for i,r in enumerate(rows) if r.input_tokens<=8192]
        class Bank:
            def prompt(self,rid,epoch):
                return prompts[rid]

        class PausingEngine(Stub):
            paused = False
            def step(self):
                if not self.paused:
                    self.paused = True
                    return dict(scheduled={},contexts={},prefill_ids=[],decode_ids=[],
                                emitted={},cached={},finished=[],preempted=[next(iter(self.jobs))],
                                step_ms=.01,**self.snapshot())
                return super().step()

        channels,peers = {},[]
        with TemporaryDirectory() as temp, ThreadPoolExecutor(12) as executor:
            for rank in range(12):
                conn,peer = Pipe()
                channels[divmod(rank,4)] = conn
                peers.append((peer,executor.submit(serve,PausingEngine(),peer,Bank())))
            try:
                cfg = replace(config(3,4),token_limit=322816,cache_tokens=1750656,multi_prefill=True)
                for epoch,label in enumerate(order()[:2]):
                    folder = Path(temp)/label
                    trial(folder,0,epoch,cfg,rows,channels)
                    result = json.loads((folder/"w0.json").read_text())
                    self.assertEqual((result["sample"],result["seed"],result["host_gib"],
                                      result["offset_ms"],result["end_ms"]),(5,7,512,300000,900000))
                    self.assertEqual(result["stats"]["finished"],len(rows))
                    self.assertNotIn("mismatches",result["stats"])
                    if not epoch:
                        self.assertGreater(result["stats"]["preemptions"],0)
                    for j,r in zip(result["jobs"],rows,strict=True):
                        self.assertEqual(j["generated"],r.output_tokens)
                        self.assertEqual(j["planned_ms"],r.arrival_ms)
                        self.assertLessEqual(j["planned_ms"],j["arrival"])
            finally:
                for conn in channels.values():
                    send(conn,"stop")
                    conn.close()
                for peer,future in peers:
                    future.result(5)
                    peer.close()

"""Synthetic timing fixtures exercise both timing modes without any hardware."""
import hashlib
import json
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

from simulator.efficiency import Meter
from simulator.frontier.time import DEVICE, GRID, MIXED, FrontierTime
from simulator.frontier_cache import CacheReplay, PageRequest
from simulator.policies.base import PolicyConfig
from simulator.policies.engine import DYNAMIC
from simulator.simulation import Config
from tools.demo import write_timing


def dynamic_tables(path):
    write_timing(path)
    for name in (GRID, DEVICE, MIXED):
        table = json.loads((path / name).read_bytes())
        table["gpu"] = "H20"
        if name != GRID:
            table["wall_grid_sha256"] = hashlib.sha256((path / GRID).read_bytes()).hexdigest()
        if name != MIXED:
            scale = 1. if name == GRID else .75
            table["decode"]["total_kv"] = [1, 512, 1024, 32 * 163_840]
            table["decode"]["ms"] = [[scale * (v + b) for v in (10, 20, 40, 250)]
                                      for b in table["decode"]["batch"]]
        (path / name).write_text(json.dumps(table), encoding="utf-8")


class TimingTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)

    def test_h200_still_combines_equal_steps(self):
        write_timing(self.path)
        model = FrontierTime(self.path)
        self.assertEqual(model.decode_ms(2, 100), model.step[2])
        self.assertEqual(model.decode_span([100, 400], 6, math.inf), (6, 6 * model.step[2]))

    def test_h20_merges_only_verified_constant_prefix(self):
        dynamic_tables(self.path)
        wall = self.path / GRID
        g = json.loads(wall.read_bytes())
        g["decode"]["ms"][0] = [301.] * len(g["decode"]["total_kv"])
        g["decode"]["ms"][2][:2] = [33., 33.]
        wall.write_text(json.dumps(g))
        for name in (DEVICE, MIXED):
            grid = json.loads((self.path / name).read_bytes())
            grid["wall_grid_sha256"] = hashlib.sha256(wall.read_bytes()).hexdigest()
            (self.path / name).write_text(json.dumps(grid))
        model = FrontierTime(self.path)
        self.assertEqual(model.decode_span([510], 6, math.inf), (6, 1806.))
        self.assertEqual(model.decode_span([510], 6, 610.), (2, 602.))
        self.assertEqual(model.decode_span([255, 257], 6, math.inf), (1, 22.))
        # Context sums are 506, 509, 512, then 515 lies on the slope.
        self.assertEqual(model.decode_span([100, 206, 200], 8, math.inf), (3, 99.))
        self.assertEqual(model.decode_span([103, 209, 203], 8, math.inf)[0], 1)
        self.assertGreater(model.decode_ms(3, 515), 33.)
        with self.assertRaises(ValueError):
            model.decode_span([model.max_kv], 6, math.inf)

    def test_h20_uses_total_kv_and_rejects_static_lookup(self):
        dynamic_tables(self.path)
        model = FrontierTime(self.path)
        meter = Meter(model)
        self.assertEqual(model.decode_ms(2, 512), 22)
        self.assertEqual(model.decode_ms(2, 768), 32)
        self.assertEqual(model.decode_ms(2, 1024), 42)
        self.assertEqual(meter.decode_ms(2, 768), 24)
        self.assertEqual(model.decode_ms(32, model.max_kv), 282)
        with self.assertRaisesRegex(ValueError, "decode_ms"):
            _ = model.step
        for b, kv in [(0, 1), (33, 1), (2, -1), (1, model.max_kv + 1)]:
            with self.assertRaises(ValueError):
                model.decode_ms(b, kv)

    def test_mixed_gpu_bundle_rejected(self):
        dynamic_tables(self.path)
        device = self.path / DEVICE
        d = json.loads(device.read_bytes())
        d["gpu"] = "H200"
        device.write_text(json.dumps(d), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "does not match"):
            FrontierTime(self.path)

    def test_mixed_host_exact_tokens_and_device_tiles(self):
        dynamic_tables(self.path)
        path = self.path / MIXED
        data = json.loads(path.read_bytes())
        data["device_base_ms"] = [80.] * 1024 + [105.] * (8192-1024)
        data["device_delta_ms"] = [[[[c/1024 + t/1024 for t in data["t"]]
                                    for c in data["c"]] for _ in data["q"]] for _ in data["b"]]
        data["host"] = [dict(q_end=[600, 601, 8192-b], owner_ms=[3., 4., 5.],
                             launch_drain_ms=[95., 150., 80.]) for b in range(1,32)]
        path.write_text(json.dumps(data))
        clock = FrontierTime(self.path)
        for q, wall, device in ((600,98.,83.), (601,154.,83.), (602,88.,83.),
                                (1021,88.,83.), (1022,113.,108.), (8189,113.,108.)):
            actual = clock.mixed_ms(q, 1024, 3, 3*2048)
            self.assertAlmostEqual(actual[0], wall)
            self.assertAlmostEqual(actual[1], device)

    def test_w1_decode_steps_and_mixed_batch(self):
        dynamic_tables(self.path)
        model = FrontierTime(self.path)
        model.observe_launch = meter = Meter(model)
        config = Config(policy=PolicyConfig(weights=(1., 1.)), engines_per_service=1)
        rows = [PageRequest("a", 0, 512, 5, tuple(range(32))),
                PageRequest("b", 0, 256, 3, tuple(range(32, 48)))]
        replay = CacheReplay(config, "weighted", DYNAMIC, 7, model=model)
        a, b = replay.run(rows, 0, 1000)
        mixed, _ = model.mixed_ms(256, 0, 1, 512)
        self.assertAlmostEqual(a.first, model.chunk_ms(512, 0, True))
        self.assertAlmostEqual(b.first, a.first + mixed)
        # After the mixed step a has 513 KV, b has 256. Both run twice
        # before the final a-only step starts with 515 KV.
        self.assertAlmostEqual(b.finish, b.first + model.decode_ms(2, 769) + model.decode_ms(2, 771))
        self.assertAlmostEqual(a.finish, b.finish + model.decode_ms(1, 515))
        self.assertAlmostEqual(meter.device_ms, .75 * a.finish)
        self.assertEqual(model.counters["decode_tokens"], 6)
        self.assertEqual(model.counters["mixed_steps"], 1)

    @unittest.skipUnless(shutil.which("c++"), "requires C++17")
    def test_w2_native_prefill_uses_dynamic_bundle(self):
        from w2 import run
        from w2.workload import prepare, Spec

        dynamic_tables(self.path)
        model, grid = run._grid(self.path)
        lib = run.open_kernel(run.compile_kernel(self.path))
        spec = Spec(0, 30_000, 0, 1)
        data = prepare([("a", 0, 512, (1, 2))], spec, 0)
        jobs, stats = run.replay(lib, grid, data, run.pack(data, 7), "weighted", DYNAMIC, spec)
        self.assertAlmostEqual(jobs["first"][0], model.chunk_ms(512, 0, True))
        self.assertAlmostEqual(stats.device, .75 * stats.busy)

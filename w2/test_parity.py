"""Compare service decisions on shared prefixes visible to both replay kernels."""
from dataclasses import replace
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from simulator.frontier.time import FrontierTime
from simulator.frontier_cache import CacheReplay, PageRequest
from simulator.matrix import ROUTES
from simulator.modes import DIAGNOSTICS
from simulator.policies.base import PolicyConfig
from simulator.policies.engine import CACHE, PD
from simulator.prefill.grid import _grid
from simulator.prefill.replay import compile_kernel, open_kernel, pack, replay
from simulator.simulation import Config
from tools.demo import write_timing
from w1.workload import PrefixIndex
from .workload import Spec, prepare


class ServiceParityTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("c++"), "requires C++17")
    def test_pd_budget_on_bursts_and_refresh_boundaries(self):
        spec = Spec(0, 32_000, 0, 1)
        rows, requests = [], []
        for at in (0, 50, 99, 100, 200, 501, 14_999, 15_000, 15_001, 30_000):
            for n in (8192, 256, 16384, 2048, 4096, 768, 32768, 512, 1024, 256):
                i = len(rows)
                rows.append((str(i), at, n, (i,) * (n // 256)))
                requests.append(PageRequest(str(i), at, n, 1, tuple(range(i*2048, i*2048+n//16))))
        data = prepare(rows, spec, 0)
        inputs = pack(data, 17)
        roles = dict(long_services=(1,), split=24576, short_max=49152, long_min=12288, weight=5.)
        base = PolicyConfig(revised=True, weights=(1., 1.), reported=True, report_delay_ms=5.)
        variants = [base, replace(base, pd_budget=False),
                    replace(base, pd_score_token_ref=8000, pd_chunk_size=256, pd_sample_ratio=.6,
                            pd_min_sample=1, pd_max_sample=8, pd_slo_a=1.25, pd_slo_b=1.)]
        buckets = []
        with TemporaryDirectory() as folder:
            path = Path(folder)
            write_timing(path)
            lib = open_kernel(compile_kernel(path))
            _, grid = _grid(path)
            for policy in variants:
                cfg = Config(policy=policy, engines_per_service=6, request_limit=2)
                sim = CacheReplay(cfg, "weighted", PD, 17, model=FrontierTime(path))
                jobs = sim.run(requests, 0, spec.window_ms)
                out, _ = replay(lib, grid, data, inputs, "weighted", PD, spec,
                                config=cfg, length_routing=roles)
                for field in ("service", "bucket", "engine", "admitted", "prefill_start", "first"):
                    np.testing.assert_allclose(out[field], [getattr(j, field) for j in jobs],
                                               rtol=0, atol=1e-8, err_msg=field)
                buckets.append(out["bucket"].tolist())
        self.assertNotEqual(buckets[0], buckets[1])
        self.assertNotEqual(buckets[0], buckets[2])

    @unittest.skipUnless(shutil.which("c++"), "requires C++17")
    def test_service_and_engine_observations(self):
        # Share exactly 512 tokens within each family. Every suffix is unique,
        # so probe points below 256 and at 384 cannot change the longest match.
        spec = Spec(0, 20_000, 1, 1)
        rows, requests, index = [], [], PrefixIndex()
        for burst, at in enumerate((0, 1000, 6000, 12_000)):
            for j, n in enumerate((768, 1024, 2048, 1024, 4096, 32768)):
                i = 6 * burst + j
                blocks = (j % 2,) * 2 + (10 + i,) * (n // 256 - 2)
                t = at + (j // 3) * 7
                rows.append((str(i), t, n, blocks))
                pages = index.pages([b for b in blocks for _ in range(16)], n)
                requests.append(PageRequest(str(i), t, n, 1, pages))
        data = prepare(rows, spec, 0)
        inputs = pack(data, 17)
        roles = dict(long_services=(1,), split=24576, short_max=49152, long_min=12288, weight=5.)
        with TemporaryDirectory() as folder:
            path = Path(folder)
            write_timing(path)
            lib = open_kernel(compile_kernel(path))
            _, grid = _grid(path)
            for mode in range(4):
                policy = PolicyConfig(revised=True, estimated=bool(mode & 1), reported=bool(mode & 2),
                                      weights=(1., 3., 1.), service_order=(2., 1., 1.),
                                      report_ms=500, report_delay_ms=7, prefix_ttl_ms=5000)
                cfg = Config(policy=policy, engines_per_service=2)
                for route in ROUTES:
                    with self.subTest(mode=mode, route=route):
                        sim = CacheReplay(cfg, route, CACHE, 17, model=FrontierTime(path))
                        jobs = sim.run(requests, 0, spec.window_ms, spec.warmup_ms)
                        out, stats = replay(lib, grid, data, inputs, route, CACHE, spec,
                                            config=cfg, length_routing=roles)
                        for field in ("service", "bucket", "engine", "reused", "admitted",
                                      "prefill_start", "first"):
                            expected = [getattr(j, field) for j in jobs]
                            np.testing.assert_allclose(out[field], expected, rtol=0, atol=1e-8,
                                                       err_msg=field)
                        for field in DIAGNOSTICS:
                            self.assertAlmostEqual(getattr(stats, field), sim.diagnostics[field],
                                                   msg=field)

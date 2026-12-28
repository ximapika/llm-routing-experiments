"""Direct predictor routing tests. No Frontier installation or traffic logs needed."""
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from simulator.efficiency import Meter
from simulator.frontier.native import NativeTiming
from simulator.frontier_cache import CacheEngine, PageRequest
from simulator.prefill.grid import _grid
from simulator.prefill.replay import compile_kernel, open_kernel, pack, replay
from simulator.policies.engine import CACHE
from simulator.simulation import Config
from w2.workload import Spec, prepare


class NativeTimingTests(unittest.TestCase):
    def test_decode_kv(self):
        def forward(q, c, contexts, idle):
            return max(contexts) / 100., 1.
        model = NativeTiming(forward).new_clock()
        with patch("simulator.efficiency.load_table", side_effect=AssertionError):
            meter = Meter(model)
        self.assertEqual(model.decode_span([300, 100], 500, 2000), (1, 3.))
        self.assertEqual(model.decode_span([301, 101], 500, 2000), (1, 3.01))
        self.assertEqual(model.decode_span([202, 200], 99, 2000), (1, 2.02))
        self.assertEqual(model.counters["decode_tokens"], 6)
        with self.assertRaises(ArithmeticError):
            NativeTiming(lambda *args: (1, 2)).new_clock().chunk_ms(5, 1, False)
        self.assertEqual(meter.device_ms, 0)

    def test_mixed_passes_every_context(self):
        from types import SimpleNamespace as Obj
        model = NativeTiming(lambda q,c,ctx,i: (max(ctx)+q, 6.)).new_clock()
        engine = CacheEngine(Config())
        engine.prefills = [Obj(req=PageRequest("a", 0, 300, 1, ()), prefill_start=None)]
        engine.decoders = [Obj(req=Obj(input_tokens=n), generated=k) for n,k in [(101,4),(102,1)]]
        self.assertEqual(engine.launch(0,model,1000,False), (0,404))
        meter = Meter(model)
        meter(engine,0,0,404,0,202)
        self.assertEqual(meter.device_ms, 3.)

    @unittest.skipUnless(shutil.which("c++"), "requires C++17")
    def test_prefill_callback(self):
        spec = Spec(0, 20000, 0, 1)
        data = prepare([("x", 0, 8448, tuple(range(33)))], spec, 0)
        calls = []
        def predict(q, c, ctx, idle):
            calls.append((q,c,ctx,idle))
            if len(calls) > 2:
                raise ArithmeticError("callback")
            return 111., 25.
        model, grid = _grid(NativeTiming(predict))
        self.assertFalse(grid.q)
        with TemporaryDirectory() as folder:
            lib = open_kernel(compile_kernel(Path(folder)))
            args = (lib,grid,data,pack(data,17),"weighted",CACHE,spec)
            roles = dict(long_services=(1,), split=24576, long_min=12288, max_short=49152,
                         short_max=49152, weight=5.)
            opt = dict(config=Config(), length_routing=roles)
            result, usage = replay(*args, **opt)
            self.assertEqual(calls, [(8192,0,(),True),(256,8192,(),False)])
            self.assertEqual(result["first"][0], 222)
            self.assertEqual(usage.device, 50)
            self.assertEqual(model.counters["frontier_steps"], 2)
            with self.assertRaisesRegex(ArithmeticError, "callback"):
                replay(*args, **opt)

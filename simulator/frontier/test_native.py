"""Direct predictor routing tests. No Frontier installation or traffic logs needed."""
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from types import SimpleNamespace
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
    def test_batch_preserves_rows_and_records_one_step(self):
        calls = []

        def scalar(q, c, contexts, idle):
            calls.append((q, c, contexts, idle))
            return 3., 2.

        def batch(prefills, contexts, idle):
            calls.append((prefills, contexts, idle))
            return 5., 4.

        model = NativeTiming(scalar, predict_batch=batch).new_clock()
        self.assertEqual(model.predict_batch([], [5]), (3., 2.))
        self.assertEqual(model.predict_batch([(1, 4)], [], True), (3., 2.))
        self.assertEqual(model.predict_batch([(8189, 0), (1, 500)], [30, 60]), (5., 4.))
        self.assertEqual(calls, [(0, 0, (5,), False), (1, 4, (), True),
                                 (((8189, 0), (1, 500)), (30, 60), False)])
        self.assertEqual(model.last_step, (5., 4.))
        self.assertEqual(model.counters, {"frontier_steps": 3})

    def test_batch_rejects_incompatible_predictors_and_invalid_steps(self):
        model = NativeTiming(lambda *args: (2., 1.)).new_clock()
        with self.assertRaisesRegex(ValueError, "native batch predictor"):
            model.predict_batch([(1, 0), (1, 5)])
        model = NativeTiming(lambda *args: (2., 1.), predict_batch=lambda *args: (1., 2.)).new_clock()
        for prefills, decode in [([], []), ([(0, 0)], [5]), ([(1, -1), (1, 0)], []),
                                 ([(1, 0)] * 32, [1]), ([(8191, 0), (1, 2)], [4]),
                                 ([(1, 0)] * 2, [-1])]:
            with self.assertRaises(ValueError):
                model.predict_batch(prefills, decode)
        with self.assertRaises(ArithmeticError):
            model.predict_batch([(10, 128), (12, 256)])
        self.assertFalse(model.counters)
        self.assertIsNone(model.last_step)

    def test_frontier_batch_attention_and_dispatch(self):
        try:
            from frontier.config import global_vars
            from frontier.operator_work.attention import attention_work_of_batch
            from frontier.scheduler.replica_scheduler.vllm_v1_iteration_policy import IterationSchedulingPolicy
            from frontier.types import ClusterType
        except ModuleNotFoundError as exc:
            if exc.name == "frontier":
                self.skipTest("optional Frontier checkout required")
            raise
        policy = IterationSchedulingPolicy()
        policy._cluster_type = ClusterType.MONOLITHIC
        policy._cudagraph_capture_sizes = [1, 2, 4, 8, 16, 24, 32]
        batches = []

        def stage(batch, replica, cluster, num_layers, layer_id):
            self.assertEqual((replica, cluster, num_layers, layer_id),
                             (0, ClusterType.MONOLITHIC, 94, 0))
            batches.append(batch)
            return SimpleNamespace(model_time_ms=5., _owner_cpu_overhead_ms=lambda: 1.,
                                   forward_launch_stall_time=lambda seconds: seconds / 2)

        pred = SimpleNamespace(_model_config=SimpleNamespace(num_layers=94), _a100_policy=policy,
                               predict_stage_execution_time=stage)
        model = NativeTiming.from_frontier(pred).new_clock()
        with patch.object(global_vars, "get_decode_cuda_graph_mode", return_value="full_decode_only"):
            self.assertEqual(model.predict_batch([(3, 8), (1, 42)], [11, 73]), (8.5, 5.))
            model.predict_batch([(2, 10), (6, 9)], idle=True)
            model.predict_step(0, 0, (20, 44, 50))
        mixed, pure, decode = batches
        self.assertEqual(mixed.request_is_decoding, [False, False, True, True])
        work = attention_work_of_batch(mixed)
        self.assertEqual((work.prefill_requests, work.decode_requests), (2, 2))
        self.assertEqual(work.query_key_pairs, 3 * 11 + 43)
        self.assertEqual(work.causal_query_key_pairs, 3 * 8 + 6 + 43)
        self.assertEqual(work.longest_decode_context_tokens, 73)
        self.assertEqual(pure.engine_idle_time, 0.5)
        self.assertEqual([b.decode_cuda_graph_metadata.runtime_mode for b in batches],
                         ["NONE", "NONE", "FULL"])
        self.assertEqual(decode.decode_cuda_graph_metadata.padded_total_tokens, 4)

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

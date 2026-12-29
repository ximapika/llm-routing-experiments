"""CPU-only checks for the V1 step observer. Engine.probe handles live validation."""
import os
import unittest
from types import SimpleNamespace as Obj
from unittest.mock import Mock, patch

from vllm_steps import Engine, host_config


class StepTest(unittest.TestCase):
    def setUp(self):
        # One previously generated token and one long prompt admitted but
        # still waiting inside the scheduler. No vLLM import or inference.
        self.req = {
            "a": Obj(num_prompt_tokens=512, num_tokens=513, num_output_tokens=1,
                     num_computed_tokens=512, status=Obj(name="RUNNING")),
            "b": Obj(num_prompt_tokens=9216, num_tokens=9216, num_output_tokens=0,
                     num_computed_tokens=512, status=Obj(name="WAITING")),
        }
        self.waiting = ["b"]
        self.scheduler = Obj(requests=self.req, schedule=self.schedule,
                             waiting=self.waiting, kv_cache_manager=Obj(usage=0.1),
                             reset_prefix_cache=Mock(return_value=True))
        self.engine = Engine.__new__(Engine)
        self.engine._engine = Obj(step=self.step, has_unfinished_requests=lambda: bool(self.req))
        self.engine._bind(self.scheduler)
        self.engine._target = {"a": 1, "b": 1}
        self.scheduled = {"a": 1, "b": 8191}
        self.out = "a"

    def schedule(self):
        self.waiting.clear()
        for k, n in self.scheduled.items():
            self.req[k].num_computed_tokens += n
            self.req[k].status.name = "RUNNING"
        return Obj(num_scheduled_tokens=self.scheduled)

    def step(self):
        batch = self.scheduler.schedule()
        self.assertEqual(batch.num_scheduled_tokens, self.scheduled)
        del self.req[self.out]
        return [Obj(request_id=self.out, finished=True, num_cached_tokens=512,
                    outputs=[Obj(token_ids=[123])])]

    def test_admission_chunk_and_completion(self):
        self.assertEqual(self.engine.snapshot(), dict(
            running=2, tokens=9729, prefills=1, prefill_tokens=9216,
            waiting=1, gpu_kv_usage=0.1))
        frame = self.engine.step()
        self.assertEqual(frame["contexts"], {"a": 512, "b": 512})
        self.assertEqual(frame["prefill_ids"], ["b"])
        self.assertEqual(frame["decode_ids"], ["a"])
        self.assertEqual(frame["cached"], {})
        self.assertEqual(frame["emitted"], {"a": 1})
        self.assertEqual(frame["tokens"], 9216)
        self.assertEqual(frame["prefill_tokens"], 9216)
        self.scheduled = {"b": 513}
        self.out = "b"
        frame = self.engine.step()
        self.assertEqual(frame["contexts"], {"b": 8703})
        self.assertEqual(frame["cached"], {"b": 512})
        self.assertEqual(frame["finished"], ["b"])
        self.assertEqual(frame["emitted"], {"b": 1})
        self.assertEqual(frame["tokens"], 0)
        self.assertEqual(self.engine.active, 0)
        self.engine.reset()
        self.scheduler.reset_prefix_cache.assert_called_once()
        self.scheduler.reset_prefix_cache.return_value = False
        with self.assertRaises(RuntimeError):
            self.engine.reset()
        with self.assertRaises(RuntimeError):
            self.engine.step()

    def test_fail_closed(self):
        with self.assertRaises(RuntimeError):
            self.engine.reset()
        self.engine._target["a"] = 2
        with self.assertRaisesRegex(RuntimeError, "completion length"):
            self.engine.step()
        with self.assertRaisesRegex(RuntimeError, "admission ledger"):
            self.engine.snapshot()

    def test_empty_steps_preemption_and_resume(self):
        self.engine._high_water["a"] = 512
        self.engine._engine.step = lambda: (self.scheduler.schedule(), [])[1]

        def preempt():
            self.req["a"].status.name = "PREEMPTED"
            self.req["a"].num_computed_tokens = 0
            return Obj(num_scheduled_tokens={})

        self.engine._original_schedule = preempt
        first = self.engine.step()
        self.assertEqual(first["preempted"], ["a"])
        self.assertEqual(first["scheduled"], {})
        self.assertEqual(first["running"], 2)
        self.assertEqual(first["prefills"], 1)
        self.assertEqual(self.engine.step()["preempted"], [])
        self.assertEqual(self.engine._lookup(self.req["a"], 0), (0, False))

        def resume():
            self.req["a"].status.name = "RUNNING"
            self.req["a"].num_computed_tokens = 513
            self.req["b"].num_computed_tokens = 8192
            self.meta = Obj(requests=[Obj(req_id=k,load_spec=Obj(
                can_load=True, lmcache_cached_tokens=512, vllm_cached_tokens=256))
                for k in ("a", "b")])
            return Obj(num_scheduled_tokens={"a": 513, "b": 7680}, kv_connector_metadata=self.meta)

        self.engine._original_schedule = resume
        frame = self.engine.step()
        self.assertEqual(frame["resumed"], ["a"])
        self.assertEqual(frame["recomputed"], {"a": 512})
        self.assertEqual(frame["external"], {"b": 256})
        self.assertEqual([row.req_id for row in self.meta.requests], ["b"])

    @patch.dict(os.environ, {"PYTHONHASHSEED": "0"}, clear=True)
    def test_host_memory_per_rank(self):
        self.assertEqual(host_config(), dict(chunk_tokens=256, gib_per_rank=64, gib_per_engine=512))
        self.assertEqual(os.environ["LMCACHE_MAX_LOCAL_CPU_SIZE"], "64")
        os.environ["LMCACHE_MAX_LOCAL_CPU_SIZE"] = "128"
        self.assertEqual(host_config()["gib_per_engine"], 1024)
        os.environ["LMCACHE_MAX_LOCAL_CPU_SIZE"] = "1024"
        with self.assertRaises(ValueError):
            host_config()

    def test_worker_fetches_prompts_by_id_and_isolates_trials(self):
        from worker import serve
        bank = Mock()
        bank.prompt.return_value = [123, 456]
        engine = Mock(active=0)
        engine.snapshot.return_value = {}
        reset = dict(kind="reset", run="A/w0", epoch=4)
        add = dict(kind="add", run="A/w0", id="0-1", output=3)
        with patch("worker.receive", side_effect=[reset, add, reset]), patch("worker.send"):
            with self.assertRaisesRegex(ValueError, "namespace"):
                serve(engine, Mock(), bank)
        bank.prompt.assert_called_once_with("0-1", 4)
        engine.add.assert_called_once_with("0-1", [123,456], 3)


if __name__ == "__main__":
    unittest.main()

"""Single-owner TP8 worker using the same synchronous V1 path as the H20 probes.

Importing this module is safe without vLLM. Construct an Engine only in the
server process under a __main__ guard. Each step runs one real scheduler
iteration. Payloads contain counters and request IDs only.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random
from time import perf_counter_ns


# Frozen from outputs/h20-pressure-20261228/profile/{holdout,yarn,dec_measure}.
FLAGS = dict(VLLM_USE_V1="1", VLLM_ENABLE_V1_MULTIPROCESSING="0",
             VLLM_WORKER_MULTIPROC_METHOD="spawn", VLLM_ATTENTION_BACKEND="FLASHINFER")
CONFIG = dict(
    dtype="bfloat16", tensor_parallel_size=8, pipeline_parallel_size=1,
    data_parallel_size=1, enable_expert_parallel=False, distributed_executor_backend="mp",
    enforce_eager=False, async_scheduling=False, max_num_batched_tokens=8192,
    max_num_seqs=32, block_size=16, enable_prefix_caching=True,
    enable_chunked_prefill=True, disable_log_stats=True, skip_tokenizer_init=True,
    gpu_memory_utilization=0.90, swap_space=0, seed=0, load_format="safetensors",
    max_model_len=163840, disable_cascade_attn=True,
    rope_scaling=dict(rope_type="yarn", factor=5.0, original_max_position_embeddings=32768),
    compilation_config=dict(level=0, cudagraph_mode="FULL_DECODE_ONLY",
                            cudagraph_capture_sizes=[1, 2, 4, 8, 16, 24, 32]),
)


class Engine:
    def __init__(self, model: str):
        for key, value in FLAGS.items():
            if os.getenv(key) != value:
                raise RuntimeError(f"Worker requires {key}={value}")

        import torch
        import vllm
        import flashinfer
        from vllm.engine.arg_utils import EngineArgs
        from vllm.sampling_params import RequestOutputKind, SamplingParams
        from vllm.v1.engine.core_client import InprocClient
        from vllm.v1.engine.llm_engine import LLMEngine

        if vllm.__version__ != "0.10.2":
            raise RuntimeError(f"Requires vLLM 0.10.2, got {vllm.__version__}")
        devices = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        if devices != ["NVIDIA H20"] * 8:
            raise RuntimeError(f"Requires eight H20 GPUs, got {devices}")
        raw = (Path(model) / "config.json").read_bytes()
        spec = json.loads(raw)
        if (spec.get("num_hidden_layers"), spec.get("num_experts"),
                spec.get("max_position_embeddings"), spec.get("rope_scaling")) != (94, 128, 40960, None):
            raise RuntimeError("Expected the unmodified Qwen3-235B-A22B configuration")
        self._vocab = spec["vocab_size"]
        self._params = lambda n: SamplingParams(temperature=0., max_tokens=n, ignore_eos=True,
                                                detokenize=False, output_kind=RequestOutputKind.DELTA)
        args = EngineArgs(model=str(model), **json.loads(json.dumps(CONFIG)))
        self._engine = LLMEngine.from_engine_args(args)
        try:
            client = self._engine.engine_core
            if not isinstance(client, InprocClient):
                raise RuntimeError("Synchronous in-process V1 scheduler required")
            scheduler = client.engine_core.scheduler
            if (scheduler.max_model_len != CONFIG["max_model_len"]
                    or scheduler.block_size != CONFIG["block_size"]
                    or not scheduler.cache_config.enable_prefix_caching):
                raise RuntimeError("Unexpected KV geometry or context limit")
            self.info = dict(vllm=vllm.__version__, torch=str(torch.__version__),
                             flashinfer=flashinfer.__version__, gpus=devices, config=CONFIG,
                             model_config_sha256=hashlib.sha256(raw).hexdigest(),
                             gpu_kv_tokens=scheduler.cache_config.num_gpu_blocks * scheduler.block_size)
            self._bind(scheduler)
        except BaseException:
            self._engine.engine_core.shutdown()
            raise

    def _bind(self, scheduler):
        self._scheduler = scheduler
        self._target = {}
        self._batch = None
        self._original_schedule = scheduler.schedule
        # Only this scheduler instance is observed. Preserve the scheduler's
        # own output and capture metadata before finished requests are freed.
        scheduler.schedule = self._schedule

    def _schedule(self):
        if self._batch is not None:
            raise RuntimeError("Multiple scheduler calls in one synchronous step")
        batch = self._original_schedule()
        requests = self._scheduler.requests
        counts = dict(batch.num_scheduled_tokens)
        # V1 increments num_computed_tokens in _update_after_schedule().
        contexts = {k: requests[k].num_computed_tokens - n for k, n in counts.items()}
        self._batch = dict(
            scheduled=counts, contexts=contexts,
            prefill_ids=[k for k in counts if not requests[k].num_output_tokens],
            decode_ids=[k for k in counts if requests[k].num_output_tokens],
            preempted=[k for k, r in requests.items() if r.status.name == "PREEMPTED"],
        )
        return batch

    @property
    def active(self) -> int:
        return len(self._target)

    def snapshot(self) -> dict:
        """Simulator admission ledger measured from live V1 request objects.

        Running includes every admitted request, even when V1 is waiting to
        schedule it. Until the first output, count the entire prompt toward
        prefill load, including cached tokens and unprocessed chunks.
        """
        scheduler = self._scheduler
        if self._target.keys() != scheduler.requests.keys():
            raise RuntimeError("vLLM requests differ from the admission ledger")
        requests = scheduler.requests.values()
        prompts = [r.num_prompt_tokens for r in requests if not r.num_output_tokens]
        return dict(running=len(requests), tokens=sum(r.num_tokens for r in requests),
                    prefills=len(prompts), prefill_tokens=sum(prompts),
                    waiting=len(scheduler.waiting), gpu_kv_usage=scheduler.kv_cache_manager.usage)

    def add(self, request_id: str, prompt_token_ids: list[int], output_tokens: int):
        if not isinstance(request_id, str) or not request_id or request_id in self._target:
            raise ValueError("Invalid or duplicate request ID")
        if not isinstance(output_tokens, int) or output_tokens <= 0 or not prompt_token_ids:
            raise ValueError("Positive input and output lengths required")
        if len(prompt_token_ids) + output_tokens > CONFIG["max_model_len"]:
            raise ValueError("Request exceeds model context")
        if min(prompt_token_ids) < 0 or max(prompt_token_ids) >= self._vocab:
            raise ValueError("Token ID outside model vocabulary")
        if self.active >= CONFIG["max_num_seqs"]:
            raise ValueError("Engine admission limit exceeded")
        self._engine.add_request(request_id, dict(prompt_token_ids=prompt_token_ids),
                                 self._params(output_tokens))
        self._target[request_id] = output_tokens

    def step(self) -> dict:
        if not self.active:
            raise RuntimeError("Cannot step an idle engine")
        self._batch = None
        start = perf_counter_ns()
        outputs = self._engine.step()
        step_ms = (perf_counter_ns() - start) / 1e6
        batch = self._batch
        if batch is None or not batch["scheduled"]:
            raise RuntimeError("Scheduler did not make progress")
        emitted, cached, finished = {}, {}, []
        for out in outputs:
            k = out.request_id
            if k in emitted or k not in batch["scheduled"] or len(out.outputs) != 1:
                raise RuntimeError(f"Unexpected V1 output for {k}")
            n = len(out.outputs[0].token_ids)
            if n != 1:
                raise RuntimeError(f"Expected one generated token per output for {k}, got {n}")
            emitted[k] = n
            if k in batch["prefill_ids"]:
                cached[k] = int(out.num_cached_tokens)
                if cached[k] < 0 or cached[k] % CONFIG["block_size"]:
                    raise RuntimeError(f"Invalid vLLM cached length for {k}")
            self._target[k] -= n
            if out.finished != (self._target[k] == 0):
                raise RuntimeError(f"Unexpected completion length for {k}")
            if out.finished:
                del self._target[k]
                finished.append(k)
        return dict(**batch, emitted=emitted, cached=cached, finished=finished,
                    step_ms=step_ms, **self.snapshot())

    def reset(self):
        if self.active or self._engine.has_unfinished_requests():
            raise RuntimeError("Cannot reset a busy engine")
        # EngineCore.reset_prefix_cache() discards the scheduler's success flag.
        if not self._scheduler.reset_prefix_cache():
            raise RuntimeError("Failed to invalidate cached GPU blocks")

    def probe(self) -> dict:
        """Check chunked prefill, APC, mixed batches and decode while idle."""
        self.reset()
        rng = random.Random(2319)
        prompt = rng.choices(range(1000, 130000), k=8208)
        partial = prompt[:1024] + rng.choices(range(1000, 130000), k=17)
        self.add("cold", prompt, 2)
        steps = [self.step() for _ in range(3)]
        self.add("repeat", prompt, 3)
        steps.append(self.step())
        self.add("shared", partial, 2)
        steps += [self.step(), self.step()]
        cached = {k: v for s in steps for k, v in s["cached"].items()}
        # V1 caps a complete prefix hit at prompt_length-1, rounded down
        # to a 16-token block, since the final logits must be recomputed.
        if (cached != {"cold": 0, "repeat": 8192, "shared": 1024}
                or steps[0]["scheduled"] != {"cold": 8192} or steps[0]["emitted"]
                or steps[1]["contexts"] != {"cold": 8192}
                or steps[4]["scheduled"] != {"repeat": 1, "shared": 17}
                or steps[5]["scheduled"] != {"repeat": 1, "shared": 1}
                or sum(sum(s["emitted"].values()) for s in steps) != 7
                or self.active or any(s["preempted"] for s in steps)):
            raise RuntimeError(f"Unexpected engine probe: {steps}")
        self.reset()
        return dict(steps=steps, cached=cached, output_tokens=7)

    def close(self):
        if self._engine is not None:
            self._scheduler.schedule = self._original_schedule
            self._engine.engine_core.shutdown()
            self._engine = None

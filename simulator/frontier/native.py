"""Use a fitted Frontier predictor directly in the routing simulator.

The scalar predictor consumes (new prefix tokens, prior prefix KV, individual
decoder KV lengths, idle flag). The optional batch predictor receives the
individual (query, cached) pairs for one shared forward. Both return wall and
device time in milliseconds. Each replay owns its clock and counters.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import isfinite
from typing import Callable

from ..constants import CHUNK


def frontier_batch_predictor(pred):
    """Bind the fitted A100 or H20 predictor and its vLLM graph policy.

    Preserve request boundaries for attention and CPU work. Summing queries
    and KV lengths first would introduce attention between unrelated prompts.
    """
    from frontier.entities import Batch, Request
    from frontier.types import ClusterType

    policy = getattr(pred, "_a100_policy", None)
    if policy is None:
        policy = pred._h20_policy

    def predict(prefills, contexts, idle):
        widths = [q for q, _ in prefills] + [1] * len(contexts)
        prior = [c for _, c in prefills] + list(contexts)
        decoding = [False] * len(prefills) + [True] * len(contexts)
        requests = [Request(0., c + q, 5, num_processed_tokens=c)
                    for c, q in zip(prior, widths, strict=True)]
        batch = Batch(0, requests, widths, is_moe=True, num_context_tokens=prior,
                      request_is_decoding=decoding)
        batch.engine_idle_time = 0.5 if idle else 0.
        batch.decode_cuda_graph_metadata = policy._build_decode_cuda_graph_metadata(batch)
        stage = pred.predict_stage_execution_time(
            batch, 0, ClusterType.MONOLITHIC,
            num_layers=pred._model_config.num_layers, layer_id=0)
        device = stage.model_time_ms
        wall = (device + stage._owner_cpu_overhead_ms()
                + stage.forward_launch_stall_time(device / 1000) * 1000)
        return wall, device

    return predict


@dataclass(frozen=True, eq=False)
class NativeTiming:
    predict: Callable
    gpu: str = "H20"
    predict_batch: Callable | None = None
    reference_sha256: str | None = None

    @classmethod
    def from_frontier(cls, pred, gpu="A100", predict=None):
        """Allow a pre-existing scalar adapter, e.g. the verified routed predictor."""
        batch = frontier_batch_predictor(pred)
        if predict is None:
            def predict(q, c, contexts=(), idle=False):
                return batch(((q, c),) if q else (), contexts, idle)
        return cls(predict, gpu=gpu, predict_batch=batch)

    def new_clock(self):
        return NativeClock(self)


class NativeClock:
    def __init__(self, source):
        self.source = source
        self.gpu = source.gpu
        self.grid = dict(gpu=self.gpu, model="Qwen3-235B-A22B", tp=8, chunk=CHUNK)
        self.counters = Counter()
        self.last_step = None

    def predict_step(self, q, c, contexts=(), idle=False):
        if (q < 0 or c < 0 or (not q and c) or not 1 <= len(contexts)+bool(q) <= 32
                or q+len(contexts) > CHUNK or any(k < 0 for k in contexts)):
            raise ValueError((q, c, contexts))
        wall, device = self.source.predict(q, c, tuple(contexts), idle)
        return self._record(wall, device, (q, c, contexts))

    def predict_batch(self, prefills, contexts=(), idle=False):
        """Price one shared step, including each decoder's single token."""
        prefills = tuple((q, c) for q, c in prefills)
        contexts = tuple(contexts)
        if not prefills:
            return self.predict_step(0, 0, contexts, idle)
        if any(q <= 0 or c < 0 for q, c in prefills):
            raise ValueError((prefills, contexts))
        if len(prefills) == 1:
            q, c = prefills[0]
            return self.predict_step(q, c, contexts, idle)
        if (len(prefills) + len(contexts) > 32 or any(k < 0 for k in contexts)
                or sum(q for q, _ in prefills) + len(contexts) > CHUNK):
            raise ValueError((prefills, contexts))
        if self.source.predict_batch is None:
            raise ValueError("Multiple prefills require a native batch predictor")
        wall, device = self.source.predict_batch(prefills, contexts, idle)
        return self._record(wall, device, (prefills, contexts))

    def _record(self, wall, device, shape):
        if not (isfinite(wall) and 0 < device <= wall):
            raise ArithmeticError((*shape, wall, device))
        self.last_step = wall, device
        self.counters["frontier_steps"] += 1
        return wall, device

    def chunk_ms(self, q, c, idle):
        return self.predict_step(q, c, (), idle)[0]

    def decode_span(self, contexts, limit, horizon):
        # The set of active requests may stay fixed, but each KV length grows.
        cost = self.predict_step(0, 0, contexts)[0]
        count = self.counters
        count["decode_steps"] += 1
        count["decode_tokens"] += len(contexts)
        count["max_batch"] = max(count["max_batch"], len(contexts))
        count["long_decode_steps"] += int(max(contexts) >= CHUNK)
        return 1, cost


def make_clock(source):
    if isinstance(source, NativeTiming):
        return source.new_clock()
    from .time import FrontierTime
    return FrontierTime(source)

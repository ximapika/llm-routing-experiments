"""Use a fitted Frontier predictor directly in the routing simulator.

The predictor consumes (new prefix tokens, prior prefix KV, individual decoder
KV lengths, idle flag) and returns wall and device time in milliseconds. A
clock owns counters for one replay only. Model weights can be shared by fork.
"""
from collections import Counter
from dataclasses import dataclass
from math import isfinite
from typing import Callable

from ..constants import CHUNK


@dataclass(frozen=True, eq=False)
class NativeTiming:
    predict: Callable
    gpu: str = "H20"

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
        if not (isfinite(wall) and 0 < device <= wall):
            raise ArithmeticError((q, c, contexts, wall, device))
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

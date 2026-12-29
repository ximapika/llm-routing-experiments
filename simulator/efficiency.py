"""Model-based device active fraction and useful MoE FLOPs; no hardware counters."""
from __future__ import annotations

from bisect import bisect_left

from .constants import TP
from .frontier.time import DEVICE, FrontierTime, load_table

# H200 SXM BF16 dense peak. The advertised 1,979 TFLOP/s uses 2:4 sparsity.
DENSE_TFLOPS = 1979 / 2


def dense_peak(grid):
    """Per-rank dense BF16 throughput, independent of the simulated KV budget."""
    if grid["gpu"] == "A100":
        return 312.0  # SXM4 80 GB, BF16 without structured sparsity.
    return 148.0 if grid["gpu"] == "H20" else DENSE_TFLOPS


# Qwen3-235B-A22B model-wide useful operations,
# including top-8 experts, router, projections and causal attention.
LAYERS, HIDDEN, QUERY, KV, HEAD, EXPERTS, TOPK, MOE, VOCAB = 94, 4096, 64, 4, 128, 128, 8, 1536, 151936
LINEAR = 2 * LAYERS * HIDDEN * (2*(QUERY+KV)*HEAD + EXPERTS + 3*TOPK*MOE)
ATTN = 4 * LAYERS * QUERY * HEAD
LOGITS = 2 * HIDDEN * VOCAB


def prefill_flops(q, c, last):
    return LINEAR*q + ATTN*(q*c + q*(q+1)//2) + LOGITS*int(last)


class Meter:
    """Account only work overlapping the measurement window. Never change execution."""
    def __init__(self, model):
        if hasattr(model, "predict_step"):
            self.model = model
            self.device_ms = self.flops = 0.0
            return
        data = load_table(model.timing_dir / DEVICE)
        self.prefill = data["prefill"]
        self.model = model
        self.axis = data["decode"]["total_kv"]
        self.ms = data["decode"]["ms"]
        if (self.axis != model.grid["decode"]["total_kv"] or
                data["decode"]["batch"] != model.grid["decode"]["batch"] or
                any(self.prefill[k] != model.prefill[k] for k in ["q","c"])):
            raise ValueError("device and wall-time grids differ")
        self.device_ms = self.flops = 0.0

    def decode_ms(self, batch, total):
        row = self.ms[batch-1]
        k = bisect_left(self.axis, total)
        if not k:
            return row[0]
        a = (total-self.axis[k-1]) / (self.axis[k]-self.axis[k-1])
        return row[k-1] + (row[k]-row[k-1])*a

    def __call__(self, engine, now, steps, cost, start, stop):
        if now >= stop or now+cost <= start:
            return
        if hasattr(self.model, "predict_step"):
            wall, device = self.model.last_step
            if wall != cost or steps not in (0, 1):
                raise ValueError("Expected a single matching native Frontier step")
            if steps:
                batch = len(engine.decoders)
                total = sum(j.req.input_tokens+j.generated-1 for j in engine.decoders)
                work = 0
            else:
                _, _, batch, total = engine.chunk
                # Each request attends only to its own prefix. Count the shared
                # device interval once, and logits only for completed prompts.
                work = sum(prefill_flops(*part) for part in engine.prefill_parts)
            ratio = (min(now+cost, stop)-max(now, start))/cost
            self.device_ms += ratio*device
            self.flops += ratio*(work + (LINEAR+LOGITS)*batch + ATTN*(total+batch))
            return
        if not steps:
            q, c, batch, total = engine.chunk
            ratio = (min(now+cost,stop)-max(now,start))/cost
            work = prefill_flops(q, c, engine.prefill_final)
            if batch:
                device = engine.mixed_device_ms
                work += (LINEAR+LOGITS)*batch + ATTN*(total+batch)
            else:
                idle = engine.last_end is None or now-engine.last_end >= 500
                device = FrontierTime.chunk_ms(self, q, c, idle)
            self.device_ms += ratio*device
            self.flops += ratio*work
            return
        batch = len(engine.decoders)
        total = sum(j.req.input_tokens+j.generated-1 for j in engine.decoders)
        # Context grows by 'batch' each step. Integrate the piecewise-linear
        # device table exactly within a constant-size span. Prorate the two
        # boundary steps when the observation window cuts through the span.
        dt = cost/steps
        first = max(0.0, (start-now)/dt)
        end = min(float(steps), (stop-now)/dt)
        i = int(first)
        while i < end:
            count = min(steps-i, max(1, int(end)-i))
            if i < first or i+1 > end:
                count = 1
                fraction = min(end,i+1)-max(first,i)
            else:
                fraction = 1.
            kv = total+i*batch
            if count>1:
                k = bisect_left(self.axis,kv)
                count = min(count, 1+(self.axis[k]-kv)//batch)
            a = self.decode_ms(batch,kv)
            b = self.decode_ms(batch,kv+(count-1)*batch) if count>1 else a
            self.device_ms += fraction*count*(a+b)/2
            self.flops += fraction*count*((LINEAR+LOGITS)*batch + ATTN*(kv+batch*(count+1)/2))
            i += count

    def results(self, engines, duration_ms):
        wall = engines * duration_ms
        active = 100*self.device_ms/wall
        mfu = 100*self.flops/(wall*TP*dense_peak(self.model.grid)*1e9)
        if not (0 <= active <= 100.00001 and 0 <= mfu <= 100):
            raise ValueError("device estimate outside physical range")
        return dict(gpu_util_pct=active, mfu_pct=mfu)

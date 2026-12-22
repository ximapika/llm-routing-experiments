"""Bridge the pure prefill and decode tables to the C++ replay kernel."""
import ctypes as ct
from functools import lru_cache

from .constants import CHUNK, PAGE
from .frontier_time import FrontierTime
from .matrix_efficiency import ATTN, LINEAR, LOGITS, Meter


def _fields(kind, names):
    return [(key, kind) for key in names.split()]


class _Grid(ct.Structure):
    _fields_ = (_fields(ct.c_int, "nq nc nk chunk page") +
                _fields(ct.c_double, "linear attention logits") +
                _fields(ct.POINTER(ct.c_int), "q c kv") +
                _fields(ct.POINTER(ct.c_double), "prefill idle device_prefill device_idle "
                                                 "step device_step"))


@lru_cache(maxsize=1)
def _grid(timing_dir=None):
    model = FrontierTime(timing_dir)
    device = Meter(model)
    p, d = model.prefill, device.prefill
    q, c, kv = p["q"], p["c"], device.axis
    batches = len(model.step)
    if q[0] != 1 or q[-1] != CHUNK or batches < 32:
        raise ValueError("incompatible timing grid")

    def axis(values):
        return (ct.c_int * len(values))(*values)

    def matrix(rows, height=len(q), width=len(c)):
        if len(rows) != height or any(len(row) != width for row in rows):
            raise ValueError("inconsistent Frontier grid dimensions")
        return (ct.c_double * (height*width))(*(v for row in rows for v in row))

    step = (ct.c_double * batches)(*(model.step[b+1] for b in range(batches)))
    return model, _Grid(len(q), len(c), len(kv), CHUNK, PAGE, LINEAR, ATTN, LOGITS,
                        axis(q), axis(c), axis(kv), matrix(p["ms"]), matrix(p["idle_ms"]),
                        matrix(d["ms"]), matrix(d["idle_ms"]), step,
                        matrix(device.ms, batches, len(kv)))

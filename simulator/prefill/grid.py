"""Bridge native Frontier step callbacks and legacy tables to the C++ replay kernel."""
import ctypes as ct
from functools import lru_cache

from ..constants import CHUNK, PAGE
from ..frontier.native import make_clock, NativeClock
from ..efficiency import ATTN, LINEAR, LOGITS, Meter


def _fields(kind, names):
    return [(key, kind) for key in names.split()]


_Predict = ct.CFUNCTYPE(ct.c_int, ct.c_int, ct.c_int, ct.c_int,
                       ct.POINTER(ct.c_double), ct.POINTER(ct.c_double))
_PredictBatch = ct.CFUNCTYPE(ct.c_int, ct.c_int, ct.POINTER(ct.c_int), ct.POINTER(ct.c_int),
                            ct.c_int, ct.POINTER(ct.c_double), ct.POINTER(ct.c_double))


class _Grid(ct.Structure):
    _fields_ = (_fields(ct.c_int, "nq nc nk chunk page") +
                _fields(ct.c_double, "linear attention logits") +
                _fields(ct.POINTER(ct.c_int), "q c kv") +
                _fields(ct.POINTER(ct.c_double), "prefill idle device_prefill device_idle "
                                                 "step device_step") +
                [("predict", _Predict), ("predict_batch", _PredictBatch)])


@lru_cache(maxsize=1)
def _grid(timing_dir=None):
    model = make_clock(timing_dir)
    if isinstance(model, NativeClock):
        grid = _Grid(0, 0, 0, CHUNK, PAGE, LINEAR, ATTN, LOGITS)
        grid.clock = model
        def predict(q, c, idle, wall, device):
            try:
                wall[0], device[0] = model.predict_step(q, c, (), bool(idle))
                return 1
            except BaseException as exc:
                grid.failure = exc
                return 0
        grid.predict = _Predict(predict)
        if model.source.predict_batch is not None:
            def predict_batch(count, q, c, idle, wall, device):
                try:
                    prefills = tuple(zip(q[:count], c[:count]))
                    wall[0], device[0] = model.predict_batch(prefills, (), bool(idle))
                    return 1
                except BaseException as exc:
                    grid.failure = exc
                    return 0
            grid.predict_batch = _PredictBatch(predict_batch)
        return model, grid
    device = Meter(model)
    p, d = model.prefill, device.prefill
    q, c, kv = p["q"], p["c"], device.axis
    batches = len(model.grid["decode"]["batch"])
    if q[0] != 1 or q[-1] != CHUNK or batches < 32:
        raise ValueError("incompatible timing grid")

    def axis(values):
        return (ct.c_int * len(values))(*values)

    def matrix(rows, height=len(q), width=len(c)):
        if len(rows) != height or any(len(row) != width for row in rows):
            raise ValueError("inconsistent Frontier grid dimensions")
        return (ct.c_double * (height*width))(*(v for row in rows for v in row))

    # The native prefill-only kernel never reads this legacy decode pointer.
    # H20 has no batch-only approximation to put in it.
    step = None if model.gpu == "H20" else (ct.c_double * batches)(*model.step.values())
    return model, _Grid(len(q), len(c), len(kv), CHUNK, PAGE, LINEAR, ATTN, LOGITS,
                        axis(q), axis(c), axis(kv), matrix(p["ms"]), matrix(p["idle_ms"]),
                        matrix(d["ms"]), matrix(d["idle_ms"]), step,
                        matrix(device.ms, batches, len(kv)))

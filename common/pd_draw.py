"""Use the W1 Python random sampler for PD rather than changing the draw."""
import ctypes as ct
from functools import lru_cache
from random import Random


@lru_cache(maxsize=131072)
def positions(draw, size, k):
    return Random(draw).sample(range(size), k)


@ct.CFUNCTYPE(ct.c_int, ct.c_double, ct.c_int, ct.c_int, ct.POINTER(ct.c_int))
def sample(draw, size, k, out):
    try:
        for i, index in enumerate(positions(draw, size, k)):
            out[i] = index
        return 1
    except Exception:
        return 0


def install(lib):
    lib.set_pd_draw.argtypes = [type(sample)]
    lib.set_pd_draw.restype = None
    lib.set_pd_draw(sample)

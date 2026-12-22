"""Pack arrivals for native prefill-only replay and verify the completed steps."""
from __future__ import annotations

import ctypes as ct
import hashlib
import os
from pathlib import Path
import subprocess

import numpy as np

from ..constants import PREFILL_BLOCK
from ..matrix import ROUTES, PREFILL_ENGINES
from ..policies.engine.pd_draw import install
from .grid import _Grid, _fields

INPUT = np.dtype([(k, 'f8') for k in ('arrival', 'tie', 'service_draw', 'bucket_draw')]
                 + [('input', 'i4')], align=True)
JOB = np.dtype([(k, 'f8') for k in ('first', 'prefill_start', 'admitted')]
               + [(k, 'i4') for k in ('service', 'engine', 'bucket', 'reused')], align=True)


class Settings(ct.Structure):
    _fields_ = (_fields(ct.c_int, "engines policy max_requests max_tokens max_prefills prefill_tokens steal cache_tokens")
                + _fields(ct.c_double, "start stop")
                + _fields(ct.c_int, "traffic services long_mask prefer_split min_long max_short")
                + _fields(ct.c_double, "affinity_weight"))


class Usage(ct.Structure):
    _fields_ = (_fields(ct.c_double, "busy device flops")
                + _fields(ct.c_int, "fallback random_bucket batch_count steals")
                + _fields(ct.c_int64, "prefill_chunks prefill_tokens evicted_blocks peak_tokens"))


def compile_kernel(directory):
    path = Path(directory) / "prefill.so"
    subprocess.run([os.environ.get("CXX", "c++"), "-O3", "-std=c++17", "-ffp-contract=off",
                    "-shared", "-fPIC", str(Path(__file__).with_name("kernel.cpp")),
                    "-o", str(path)], check=True)
    return path


def open_kernel(path):
    lib = ct.CDLL(str(path))
    lib.replay.restype = ct.c_int
    lib.replay.argtypes = [ct.c_int, ct.c_void_p, ct.c_void_p, ct.POINTER(Settings), ct.POINTER(_Grid),
                           ct.c_int, ct.c_void_p, ct.c_void_p, ct.POINTER(Usage), ct.c_char_p, ct.c_int]
    install(lib)
    return lib


def pack(data, seed):
    """Pair the three independent draws by request ID across policies."""
    rows = np.empty(len(data.ids), dtype=INPUT)
    rows['arrival'], rows['input'] = data.arrival, data.lengths
    for key, purpose in [('tie', 'tie'), ('service_draw', 'service'), ('bucket_draw', 'bucket')]:
        rows[key] = [(int.from_bytes(hashlib.sha256(f"{seed}:{uid}:{purpose}".encode()).digest()[:8],
                                    "big") >> 11) / 2**53 for uid in data.ids]
    return rows


def replay(lib, grid, data, inputs, route, policy, spec, *, config, length_routing):
    """A single cold start. Preserve final completions beyond the scoring cutoff."""
    n = len(inputs)
    if not (n and inputs.dtype == INPUT and inputs.flags.c_contiguous
            and data.indexes.shape == (n+1,) and data.indexes[0] == 0
            and data.indexes.dtype == data.paths.dtype == np.int32
            and data.paths.shape == (data.indexes[-1], 2)
            and data.indexes.flags.c_contiguous and data.paths.flags.c_contiguous):
        raise ValueError("Invalid replay arrays")
    nseg = 1 + int(data.paths[:, 0].max(initial=-1))
    if nseg > len(data.paths) or np.any(data.paths < 0):
        raise ValueError("Invalid segment ID or depth")
    roles = length_routing
    cfg = Settings(config.engines_per_service, PREFILL_ENGINES.index(policy), config.request_limit, config.token_limit,
                   config.policy.prefill_limit, config.policy.prefill_token_limit, config.steal_after,
                   config.cache_tokens, spec.warmup_ms, spec.window_ms, ROUTES.index(route), len(config.policy.weights),
                   sum(1 << s for s in roles["long_services"]), roles["split"], roles["long_min"],
                   roles["short_max"], roles["weight"])
    out = np.empty(n, dtype=JOB)
    stats, error = Usage(), ct.create_string_buffer(256)
    rc = lib.replay(n, inputs.ctypes.data, out.ctypes.data, cfg, grid, nseg,
                    data.indexes.ctypes.data, data.paths.ctypes.data, stats, error, len(error))
    if rc:
        raise ValueError(error.value.decode())
    cached = out["reused"]
    new_tokens = data.lengths - cached
    if (np.any(cached < 0) or np.any(cached % PREFILL_BLOCK) or np.any(new_tokens <= 0)
            or stats.prefill_tokens != int(new_tokens.sum()) or stats.peak_tokens > cfg.cache_tokens
            or stats.prefill_chunks != int(((new_tokens + grid.chunk-1)//grid.chunk).sum())):
        raise ValueError("Inconsistent prefill accounting")
    return out, stats

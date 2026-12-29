"""Pack arrivals for native prefill-only replay and verify the completed steps."""
from __future__ import annotations

import ctypes as ct
from contextlib import contextmanager
import hashlib
import math
import os
from pathlib import Path
import subprocess
import tempfile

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
                + _fields(ct.c_double, "affinity_weight")
                + _fields(ct.c_int, "revised estimated reported")
                + _fields(ct.c_double, "report_ms report_delay_ms prefix_ttl_ms")
                + _fields(ct.POINTER(ct.c_double), "weights service_order")
                + _fields(ct.c_double, "service_hit_weight prefill_bs_weight engine_hit_weight load_weight")
                + _fields(ct.c_int, "top_k_buckets length_split")
                + _fields(ct.c_double, "length_z length_a length_b length_c length_d extension_e extension_f")
                + _fields(ct.c_int, "length_steal_after batch_queue_size dynamic_sorted")
                + _fields(ct.c_int, "pd_budget pd_score_token_ref pd_chunk_size pd_min_sample pd_max_sample")
                + _fields(ct.c_double, "pd_slo_a pd_slo_b pd_sample_ratio")
                + _fields(ct.c_int, "multi_prefill"))


class Usage(ct.Structure):
    _fields_ = (_fields(ct.c_double, "busy device flops")
                + _fields(ct.c_int, "fallback random_bucket batch_count steals")
                + _fields(ct.c_int64, "prefill_chunks prefill_tokens evicted_blocks peak_tokens")
                + _fields(ct.c_int, "service_n service_predicted service_false engine_n engine_predicted engine_false load_n")
                + _fields(ct.c_double, "service_hit_ae engine_hit_ae load_ae")
                + _fields(ct.c_int64, "prefill_steps multi_prefill_steps max_prefill_batch peak_pinned_tokens")
                + _fields(ct.c_int64, "same_step_reused_tokens same_step_hits"))


def _compile(path):
    subprocess.run([os.environ.get("CXX", "c++"), "-O3", "-std=c++17", "-ffp-contract=off",
                    "-shared", "-fPIC", str(Path(__file__).with_name("kernel.cpp")),
                    "-o", str(path)], check=True)
    return path


def compile_kernel(directory):
    return _compile(Path(directory) / "prefill.so")


@contextmanager
def temporary_kernel():
    """NFS can retain a mapped .so until process exit. Avoid removing its parent."""
    fd, name = tempfile.mkstemp(suffix=".so", prefix="llmr-prefill-")
    os.close(fd)
    path = Path(name)
    try:
        yield _compile(path)
    finally:
        path.unlink(missing_ok=True)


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
    if config.multi_prefill and not grid.predict_batch:
        raise ValueError("multi_prefill requires native Frontier batch timing")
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
    p = config.policy
    vector = ct.c_double * len(p.weights)
    split = p.length_split
    window = p.length_window or (0, split, split, math.log(4), 2 * split)
    cfg = Settings(config.engines_per_service, PREFILL_ENGINES.index(policy), config.request_limit, config.token_limit,
                   config.policy.prefill_limit, config.policy.prefill_token_limit, config.steal_after,
                   config.cache_tokens, spec.warmup_ms, spec.window_ms, ROUTES.index(route), len(config.policy.weights),
                   sum(1 << s for s in roles["long_services"]), roles["split"], roles["long_min"],
                   roles["short_max"], roles["weight"], p.revised, p.estimated, p.reported,
                   p.report_ms, p.report_delay_ms, p.prefix_ttl_ms,
                   vector(*p.weights), vector(*p.service_order) if p.service_order else None,
                   p.cache_hit_weight, p.prefill_bs_weight, p.prefix_match_weight, p.load_weight,
                   p.top_k_buckets or 0, split, *window, p.extension_e, p.extension_f,
                   p.length_steal_after, p.batch_queue_size, p.dynamic_sorted,
                   p.pd_budget, config.token_limit if p.pd_score_token_ref is None else p.pd_score_token_ref,
                   p.pd_chunk_size, p.pd_min_sample, p.pd_max_sample, p.pd_slo_a, p.pd_slo_b, p.pd_sample_ratio,
                   config.multi_prefill)
    out = np.empty(n, dtype=JOB)
    stats, error = Usage(), ct.create_string_buffer(256)
    grid.failure = None
    if config.multi_prefill:
        before = grid.clock.counters["frontier_steps"]
    rc = lib.replay(n, inputs.ctypes.data, out.ctypes.data, cfg, grid, nseg,
                    data.indexes.ctypes.data, data.paths.ctypes.data, stats, error, len(error))
    if rc:
        if getattr(grid, "failure", None) is not None:
            raise grid.failure
        raise ValueError(error.value.decode())
    cached = out["reused"]
    if config.multi_prefill and grid.clock.counters["frontier_steps"] - before != stats.prefill_steps:
        raise ValueError("Expected one native prediction per physical prefill step")
    new_tokens = data.lengths - cached
    minimum = int(((new_tokens + grid.chunk-1)//grid.chunk).sum())
    # A partially filled step can split the last request once before its own
    # full chunks. The other requests in that step must all finish together.
    if (np.any(cached < 0) or np.any(cached % PREFILL_BLOCK) or np.any(new_tokens <= 0)
            or stats.prefill_tokens != int(new_tokens.sum()) or stats.peak_tokens > cfg.cache_tokens
            or not 0 <= stats.same_step_hits <= n
            or not stats.same_step_hits * PREFILL_BLOCK <= stats.same_step_reused_tokens <= int(cached.sum())
            or not 0 < stats.peak_pinned_tokens <= stats.peak_tokens
            or not 1 <= stats.prefill_steps <= stats.prefill_chunks
            or not minimum <= stats.prefill_chunks <= minimum + stats.multi_prefill_steps
            or not 0 <= stats.multi_prefill_steps <= stats.prefill_steps
            or not stats.multi_prefill_steps <= stats.prefill_chunks - stats.prefill_steps <= (
                stats.max_prefill_batch - 1) * stats.multi_prefill_steps
            or not 1 <= stats.max_prefill_batch <= (min(32, cfg.max_requests) if cfg.multi_prefill else 1)):
        raise ValueError("Inconsistent prefill accounting")
    return out, stats

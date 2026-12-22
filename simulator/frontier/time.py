"""Interpolate Frontier's pure and mixed step H200 TP8 predictions."""
from __future__ import annotations

from bisect import bisect_left
from collections import Counter
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path

from ..constants import CHUNK

DEFAULT_TIMING_DIR = Path("artifacts/timing")
GRID = "frontier_grid.json"
MIXED = "frontier_mixed_grid.json"
DEVICE = "frontier_device_grid.json"


def configure_timing(path):
    """Set the default for this process and workers started with spawn."""
    os.environ["LLM_ROUTING_TIMING_DIR"] = str(Path(path).resolve())


def _directory(path):
    if path is None:
        path = os.environ.get("LLM_ROUTING_TIMING_DIR", DEFAULT_TIMING_DIR)
    return Path(path).resolve()


@lru_cache(maxsize=6)
def _read(path, mtime_ns):
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def _table(path):
    return _read(path, path.stat().st_mtime_ns)


def load_table(path):
    return _table(path)[0]


def timing_metadata(timing_dir=None):
    directory = _directory(timing_dir)
    wall, sha = _table(directory / GRID)
    result = {"timing_sha256": sha, "frontier_commit": wall["frontier_commit"]}
    for name, key in ((DEVICE, "device_sha256"), (MIXED, "mixed_sha256")):
        grid, digest = _table(directory / name)
        if (grid.get("frontier_commit") != wall["frontier_commit"]
                or grid.get("wall_grid_sha256") != sha):
            raise ValueError(f"{name} does not match {GRID}")
        result[key] = digest
    return result


def bracket(axis, n):
    i = bisect_left(axis, n)
    if i == len(axis) or n < axis[0]:
        raise ValueError(f"outside exported timing table: {n}")
    if axis[i] == n:
        return i, i, 0.0
    return i-1, i, (n-axis[i-1]) / (axis[i]-axis[i-1])


class FrontierTime:
    def __init__(self, timing_dir=None):
        self.timing_dir = _directory(timing_dir)
        self.grid = load_table(self.timing_dir / GRID)
        g = self.grid
        if (g["tp"], g["gpu"], g["model"], g["chunk"], g["idle_threshold_ms"]) != (
                8, "H200", "Qwen3-235B-A22B", CHUNK, 500):
            raise ValueError("wrong Frontier grid configuration")
        self.prefill = g["prefill"]
        self.mixed = load_table(self.timing_dir / MIXED)
        if self.mixed["q"][-1] != CHUNK or self.mixed["b"][-1] < 31:
            raise ValueError("incompatible mixed step grid")
        decode = g["decode"]
        # With this specific balanced EP1 model CPU launch dominates. Verify that
        # each batch row is constant before skipping across decode iterations.
        if any(len(set(row)) != 1 for row in decode["ms"]):
            raise ValueError("context-dependent decode requires stepwise interpolation")
        self.step = {b: row[0] for b, row in zip(decode["batch"], decode["ms"])}
        self.max_kv = decode["total_kv"][-1]
        self.counters = Counter()

    def chunk_ms(self, q, c, idle):
        t = self.prefill
        u, v, a = bracket(t["q"], q)
        x, y, b = bracket(t["c"], c)
        grid = t["idle_ms" if idle else "ms"]
        return ((1-a) * ((1-b)*grid[u][x] + b*grid[u][y])
                + a * ((1-b)*grid[v][x] + b*grid[v][y]))

    def mixed_ms(self, q, c, batch, total):
        """One prefill chunk plus a single token per active decoder.

        The last q knot denotes a full budget (8192 - batch). Decode
        context is the mean over active sequences, in tokens.
        """
        if not 0 < q <= CHUNK - batch or not 1 <= batch <= 31:
            raise ValueError("invalid mixed batch")
        grid = self.mixed
        u, v, a = bracket(grid["b"], batch)
        i, j, e = bracket(grid["q"], CHUNK if q + batch == CHUNK else q)
        k, l, f = bracket(grid["c"], c)
        x, y, g = bracket(grid["t"], total / batch)
        def interp(rows):
            def plane(row):
                return ((1-f)*((1-g)*row[k][x] + g*row[k][y]) +
                        f*((1-g)*row[l][x] + g*row[l][y]))
            def block(b):
                low = plane(b[i])
                return low if i == j else (1-e)*low + e*plane(b[j])
            low = block(rows[u])
            return low if u == v else (1-a)*low + a*block(rows[v])
        return interp(grid["ms"]), interp(grid["device_ms"])

    def prefill_ms(self, length, cached, idle):
        if not 0 <= cached < length:
            raise ValueError("invalid cached token count")
        self.counters["prefill_calls"] += 1
        self.counters["cached_prefills"] += int(cached > 0)
        self.counters["long_prefills"] += int(length > CHUNK)
        total = 0.0
        while cached < length:
            q = min(CHUNK, length - cached)
            total += self.chunk_ms(q, cached, idle)
            cached += q
            idle = False
            self.counters["prefill_chunks"] += 1
        return total

    def decode_span(self, contexts, limit, horizon):
        batch = len(contexts)
        cost = self.step[batch]
        count = limit if math.isinf(horizon) else min(limit, max(1, int(horizon / cost)))
        if sum(contexts) + (count-1)*batch > self.max_kv:
            raise ValueError("decode context exceeds timing grid")
        self.counters["decode_steps"] += count
        self.counters["decode_tokens"] += count * batch
        self.counters["max_batch"] = max(self.counters["max_batch"], batch)
        self.counters["long_decode_steps"] += min(count, max(0, max(contexts)+count-CHUNK))
        return count, count * cost

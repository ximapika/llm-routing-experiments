"""Interpolate single-engine H200 and H20 TP8 timing tables."""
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
        if (any(grid.get(k) != wall[k] for k in ("frontier_commit", "gpu", "model", "tp",
                                                 "chunk", "idle_threshold_ms"))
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
        self.gpu = g["gpu"]
        if self.gpu not in ("H200", "H20") or (
                g["tp"], g["model"], g["chunk"], g["idle_threshold_ms"]) != (
                8, "Qwen3-235B-A22B", CHUNK, 500):
            raise ValueError("wrong Frontier grid configuration")
        if self.gpu == "H20":
            timing_metadata(self.timing_dir)
        self.prefill = g["prefill"]
        self.mixed = load_table(self.timing_dir / MIXED)
        if self.mixed["q"][-1] != CHUNK or self.mixed["b"][-1] < 31:
            raise ValueError("incompatible mixed step grid")
        self._host = self.mixed.get("host")
        if self._host is not None and (
                len(self._host) != 31 or "device_delta_ms" not in self.mixed or
                len(self.mixed["device_base_ms"]) != CHUNK or
                any(row["q_end"][-1] != CHUNK - b for b, row in enumerate(self._host, 1))):
            raise ValueError("incompatible mixed timing anchors")
        decode = g["decode"]
        self._kv = decode["total_kv"]
        self._decode = decode["ms"]
        if (not self._kv or any(a >= b for a, b in zip(self._kv, self._kv[1:]))
                or decode["batch"] != list(range(1, len(self._decode) + 1))
                or any(len(row) != len(self._kv) or any(not 0 < v < math.inf for v in row)
                       for row in self._decode)):
            raise ValueError("incompatible decode timing grid")
        self.max_kv = self._kv[-1]
        # All knots up to this point have exactly the same wall time. Linear
        # interpolation is constant throughout that prefix, including its end.
        self._flat_until = tuple(
            next((self._kv[i-1] for i, v in enumerate(row) if v != row[0]), self.max_kv)
            for row in self._decode)
        # Only the legacy H200 predictor guarantees context-independent wall time.
        self._step = None
        if self.gpu == "H200":
            if not all(end == self.max_kv for end in self._flat_until):
                raise ValueError("expected constant decode rows for the H200 timing grid")
            self._step = {b: row[0] for b, row in enumerate(self._decode, 1)}
        self.counters = Counter()

    @property
    def step(self):
        if self._step is None:
            raise ValueError("H20 decode requires decode_ms(batch, total_kv)")
        return self._step

    def decode_ms(self, batch, total_kv):
        """Wall time for one token per active decoder, using KV before this step."""
        if not 1 <= batch <= len(self._decode) or not 0 <= total_kv <= self.max_kv:
            raise ValueError("decode context or batch outside timing grid")
        row = self._decode[batch - 1]
        if total_kv <= self._flat_until[batch - 1]:
            return row[0]
        # Mirror the device meter's lower-end clamp for very short contexts.
        k = bisect_left(self._kv, total_kv)
        if not k or self._kv[k] == total_kv:
            return row[k]
        frac = (total_kv - self._kv[k-1]) / (self._kv[k] - self._kv[k-1])
        return row[k-1] + frac * (row[k] - row[k-1])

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
        if self._host is not None:
            row = self._host[batch-1]
            pos = bisect_left(row["q_end"], q)
            device = grid["device_base_ms"][q+batch-1] + interp(grid["device_delta_ms"])
            return row["owner_ms"][pos] + max(row["launch_drain_ms"][pos], device), device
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
        total = sum(contexts)
        cost = self.decode_ms(batch, total)
        # The efficiency meter and TPS sampler divide spans into equal-duration
        # steps. Stop before the first step whose cost can change with KV.
        count = 1
        end = self._flat_until[batch - 1]
        if total <= end:
            count = limit if math.isinf(horizon) else min(limit, max(1, int(horizon / cost)))
            if end != self.max_kv:
                count = min(count, 1 + (end - total) // batch)
        if total + (count-1)*batch > self.max_kv:
            raise ValueError("decode context exceeds timing grid")
        self.counters["decode_steps"] += count
        self.counters["decode_tokens"] += count * batch
        self.counters["max_batch"] = max(self.counters["max_batch"], batch)
        self.counters["long_decode_steps"] += min(count, max(0, max(contexts)+count-CHUNK))
        return count, count * cost

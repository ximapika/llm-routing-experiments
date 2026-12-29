"""Read the W2 JSONL schema, sample within phases and index complete prefixes."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, replace
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from simulator.constants import PREFILL_BLOCK as BLOCK
from tools.trace import trace_file

LIMIT = 163_840
SHORT, LONG = 2_048, 32_768
WINDOW, WARM = 1_200_000, 120_000


@dataclass(frozen=True)
class Spec:
    start_ms: int
    window_ms: int | None = None
    warmup_ms: int = WARM
    sample_denominator: int = 20
    sample_seed: int = 0
    windows: int = 1

    def __post_init__(self):
        if type(self.windows) is not int or self.windows not in (1, 2):
            raise ValueError("Expected one or two replay windows")
        if self.window_ms is None:
            object.__setattr__(self, "window_ms", WINDOW // self.windows)
        if not 0 <= self.warmup_ms < self.window_ms:
            raise ValueError("Expected 0 <= warmup-ms < window-ms")
        if self.sample_denominator < 1:
            raise ValueError("sample-denominator must be positive")

    @property
    def scored_ms(self):
        return self.window_ms - self.warmup_ms

    @property
    def sampling_ms(self):
        """Length of the first of two sampling intervals, independent of replay resets."""
        return self.windows * self.window_ms // 2

    @classmethod
    def from_args(cls, args):
        return cls(args.start_ms, args.window_ms, args.warmup_ms,
                   args.sample_denominator, args.sample_seed, args.windows)


def add_arguments(parser: argparse.ArgumentParser):
    parser.add_argument("--trace", type=Path, default=Path(__file__).resolve().parent / "trace",
                        help="Local JSONL file, optionally gzipped, or directory (default: w2/trace)")
    parser.add_argument("--start-ms", type=int,
                        help="Inclusive start in ms (default: start of first sampling interval)")
    parser.add_argument("--output", type=Path, default=Path("artifacts/w2"))
    parser.add_argument("--windows", type=int, choices=(1, 2), default=1,
                        help="Continuous replay by default. Use 2 for two independent cold starts.")
    parser.add_argument("--window-ms", type=int,
                        help="Duration of each replay window (default: 1200000 divided by --windows)")
    parser.add_argument("--warmup-ms", type=int, default=WARM, help="Unscored prefix of each window")
    parser.add_argument("--sample-denominator", type=int, default=20, help="Retain 1/N in each phase")
    parser.add_argument("--sample-seed", type=int, default=0)


def resolve_inputs(args):
    """Align both replay modes to the original sampling clock."""
    spec = Spec.from_args(args)
    path, start = resolve_trace(args.trace, args.start_ms, spec.sampling_ms)
    return path, replace(spec, start_ms=start)


def resolve_trace(path: Path, start_ms: int | None, window_ms: int) -> tuple[Path, int]:
    """Select a single file and align the first window to the trace clock."""
    path = trace_file(path)
    if window_ms <= 0:
        raise ValueError("window-ms must be positive")
    if start_ms is None:
        first = next(_records(path), None)
        if first is None:
            raise ValueError("Empty trace")
        _, _, at, raw = first
        if raw:
            # Compare in seconds at the nearest boundary. Directly flooring
            # 0.3 / 0.1, for example, would put the first row a window early.
            boundary = round(at * 1000 / window_ms) * window_ms
            start_ms = boundary if at >= boundary / 1000 else boundary - window_ms
        else:
            start_ms = int(at // window_ms) * window_ms
    return path, start_ms


def _records(path):
    """Yield arrival times in their native units to retain sub-millisecond precision."""
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    with opener(path, "rb") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("Expected one JSON object per line")
                raw = "arrival_ms" not in row
                at = row.get("timestamp" if raw else "arrival_ms")
                if type(at) not in (int, float) or not math.isfinite(at):
                    raise ValueError("Expected finite arrival_ms or timestamp")
            except (ValueError, OverflowError) as exc:
                raise ValueError(f"Invalid trace at line {number}: {exc}") from None
            yield number, row, at, raw


@dataclass
class Data:
    ids: list[str]
    arrival: np.ndarray
    lengths: np.ndarray
    indexes: np.ndarray
    paths: np.ndarray
    meta: dict


def radix(chains):
    """Split paths at every branch and every end, never join similar suffixes."""
    order = sorted(range(len(chains)), key=chains.__getitem__)
    paths = [[] for _ in order]
    stack = [(0, len(order), 0)]
    segment = 0
    while stack:
        lo, hi, depth = stack.pop()
        while lo < hi:
            first = chains[order[lo]]
            if len(first) == depth:
                lo += 1
                continue
            end = lo + 1
            while end < hi and chains[order[end]][depth] == first[depth]:
                end += 1
            last = chains[order[end-1]]
            stop = depth + 1
            while stop < min(len(first), len(last)) and first[stop] == last[stop]:
                stop += 1
            for j in range(lo, end):
                paths[order[j]].append((segment, stop))
            if end-lo > 1 and len(last) > stop:
                stack.append((lo, end, stop))
            segment += 1
            lo = end
    idx = np.cumsum([0] + [len(path) for path in paths], dtype=np.int64)
    if idx[-1] > np.iinfo(np.int32).max or len(chains) > np.iinfo(np.int32).max:
        raise ValueError("Window exceeds the 32-bit kernel index range")
    edges = np.array([v for path in paths for v in path], dtype=np.int32).reshape((-1, 2))
    return idx.astype(np.int32), edges


def read_windows(path, spec):
    """Read the two sampling intervals. Sorting is stable for simultaneous arrivals."""
    rows = [[], []]
    excluded = [[], []]
    seen = set()
    hash_type = None
    # Compare boundaries in the input clock, then subtract the window origin
    # before scaling seconds to milliseconds. Multiplying epoch times first
    # can collapse distinct arrivals onto the same timestamp.
    bounds = [spec.start_ms, spec.start_ms + spec.sampling_ms,
              spec.start_ms + spec.windows * spec.window_ms]
    seconds = [t / 1000 for t in bounds]
    for number, row, at, raw in _records(path):
        start, middle, end = seconds if raw else bounds
        if not start <= at < end:
            continue
        w = int(at >= middle)
        relative = at - (middle if w else start)
        if raw:
            relative *= 1000
        try:
            uid = row["request_id"]
            if raw and type(uid) is int:
                uid = str(uid)
            if not isinstance(uid, str) or not uid.strip() or uid in seen:
                raise ValueError("Expected a nonempty, unique request_id")
            seen.add(uid)
            if raw and row.get("type", "text") != "text":
                raise ValueError("Expected text requests")
            length = row["input_length" if raw else "input_tokens"]
            chain = row["input_block_hash_ids" if raw else "block_hashes"]
            if type(length) is not int or length <= 0:
                raise ValueError("Input length must be a positive integer")
            # Native traces include a final partial block. Only complete
            # blocks can be reused, including when the input is < one block.
            complete, tail = divmod(length, BLOCK)
            expected = complete + int(raw and tail != 0)
            if not isinstance(chain, list) or len(chain) != expected:
                raise ValueError(f"Expected {expected} ordered block hashes")
            if chain and hash_type is None:
                hash_type = type(chain[0])
            if chain and (hash_type not in (int, str) or
                          any(type(h) is not hash_type or h == "" for h in chain)):
                raise ValueError("Block hashes must be uniformly integers or nonempty strings")
            if length > LIMIT:
                excluded[w].append(length)
                continue
            rows[w].append((uid, relative, length, tuple(chain[:complete])))
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            raise ValueError(f"Invalid trace at line {number}: {exc}") from None
    for window in rows:
        window.sort(key=lambda r: r[1])
    return rows, excluded


def sample_indices(rows, spec):
    """Bottom-k by request ID, rounded half up separately in each phase."""
    if spec.sample_denominator == 1:
        return list(range(len(rows)))
    groups = [[], []]
    for i, (uid, arrival, _, _) in enumerate(rows):
        key = hashlib.sha256(f"w2:{spec.sample_seed}:{uid}".encode()).digest()
        groups[arrival >= spec.warmup_ms].append((key, i))
    d = spec.sample_denominator
    return sorted(i for g in groups for _, i in sorted(g)[:(len(g) + d//2)//d])


def prepare(rows, spec, w, excluded=()):
    cohort = sorted(n for _, t, n, _ in rows if t >= spec.warmup_ms)
    if not cohort:
        raise ValueError(f"No scored requests in window {w+1}. Check times and try --sample-denominator 1.")
    ids, arrival, lengths, chains = map(list, zip(*rows))
    idx, paths = radix(chains)
    start = spec.start_ms + w * spec.window_ms
    short = sum(k <= SHORT for k in cohort)
    long = sum(k >= LONG for k in cohort)
    hist = Counter(k.bit_length()-1 for k in cohort)
    meta = dict(start_ms=start, end_ms=start+spec.window_ms, requests=len(rows),
                input_tokens=sum(lengths), excluded=len(excluded), excluded_input_tokens=sum(excluded),
                longest=max(lengths), scored=len(cohort), scored_input_tokens=sum(cohort),
                scored_rps=1000*len(cohort)/spec.scored_ms,
                short=short, long=long, middle=len(cohort)-short-long,
                log2_bins={str(i): v for i,v in sorted(hist.items())},
                percentiles={str(p): cohort[(p*len(cohort)-1)//100] for p in (50,90,95,99)})
    return Data(ids, np.array(arrival, dtype=np.float64), np.array(lengths, dtype=np.int32),
                idx, paths, meta)


def prepare_windows(parts, spec, excluded):
    """Build fresh radix indexes from the selected rows, one per replay window."""
    if len(parts) != 2 or len(excluded) != 2:
        raise ValueError("Expected two sampling intervals")
    if spec.windows == 2:
        return [prepare(rows, spec, i, excluded[i]) for i, rows in enumerate(parts)]
    # Local segment numbers from separately built radix trees cannot be joined.
    # Shift only the second interval's relative arrival clock. Ties retain file order.
    rows = list(parts[0])
    rows.extend((uid, t + spec.sampling_ms, n, chain) for uid, t, n, chain in parts[1])
    return [prepare(rows, spec, 0, [*excluded[0], *excluded[1]])]


def load(path, spec, *, include_full=False):
    """Sample within the original phases before building replay windows."""
    parts, excluded = read_windows(path, spec)
    selected = [[rows[j] for j in sample_indices(rows, spec)] for rows in parts]
    sample = prepare_windows(selected, spec, excluded)
    full = []
    if include_full:
        full = (sample if all(len(a) == len(b) for a, b in zip(parts, selected))
                else prepare_windows(parts, spec, excluded))
    for i, data in enumerate(sample):
        rows = parts[i:i+1] if spec.windows == 2 else parts
        data.meta.update(eligible=sum(map(len, rows)),
                         eligible_scored=sum(t + j*spec.sampling_ms >= spec.warmup_ms
                                             for j, part in enumerate(rows) for _, t, _, _ in part))
    return sample, full


def source_info(spec):
    return dict(block_tokens=BLOCK, context_limit=LIMIT,
                sampling=dict(method="request_id_sha256_bottom_k", strata=["warmup", "scored"],
                              intervals=2, interval_ms=spec.sampling_ms, phase_split_ms=spec.warmup_ms,
                              denominator=spec.sample_denominator, seed=spec.sample_seed))

"""Index complete prefix pages for W1, sharing prefixes throughout each replay."""
from __future__ import annotations

from array import array
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path

from simulator.constants import PAGE
from simulator.frontier_cache import PageRequest
from simulator.policies.service.routing import hash32
from .access import DEFAULT_MODEL, records as trace_records, resolve_trace

BLOCK_BYTES = 1024
WINDOW, WARM = 1_200_000, 120_000


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def message_blocks(tools, messages, input_tokens):
    """Chain hashes of the supplied content only. The last offset spans the entire input."""
    if not isinstance(messages, list) or not messages or not all(
            isinstance(m, dict) and m.get("role") for m in messages):
        raise ValueError("expected block_hashes or a nonempty list of messages with roles")
    if tools is not None and not isinstance(tools, list):
        raise ValueError("tools must be a list")
    content = (_canonical(tools) if tools else b"") + _canonical(messages)
    size = len(content)
    width = max(BLOCK_BYTES, (size + input_tokens - 1) // input_tokens)
    parent = b""
    blocks = []
    for offset in range(0, size, width):
        block = content[offset:offset + width]
        digest = hashlib.blake2b(block, digest_size=16).digest()
        parent = hashlib.blake2b(parent + digest, digest_size=16).digest()
        blocks.append((parent, (offset + len(block)) * input_tokens // size))
    return blocks


class PrefixIndex:
    """Assign each prefix a dense page ID. Never match an equal suffix across branches."""
    def __init__(self):
        self.next_id = 1
        self.exact = {}
        self.ends = {}
        self.ranges = {}

    def pages(self, hashes, length):
        if not isinstance(hashes, list) or len(hashes) != length // PAGE:
            raise ValueError(f"expected one block_hash per complete {PAGE}-token page")
        result = array("I")
        parent = 0
        for value in hashes:
            if type(value) not in (str, int) or value == "":
                raise ValueError("block hashes must be nonempty strings or integers")
            parent = self.exact.setdefault((parent, value), self.next_id)
            if parent == self.next_id:
                self.next_id += 1
            result.append(parent)
        return result

    def message_pages(self, blocks, length):
        """Stabilize estimated token boundaries at their first observed arrival."""
        result = array("I")
        for i, (key, end) in enumerate(blocks):
            left = len(blocks) - i - 1
            preferred = self.ends.setdefault(key, end)
            stop = min(preferred, length - left) if left else end
            count = stop // PAGE - len(result)
            if count <= 0:
                continue
            run = self.ranges.setdefault((result[-1] if result else 0, key), array("I"))
            extra = count - len(run)
            if extra > 0:
                run.extend(range(self.next_id, self.next_id + extra))
                self.next_id += extra
            result.extend(run[:count])
        if len(result) != length // PAGE:
            raise ValueError("incomplete message prefix")
        return result


def _request(data, index):
    rid = data.get("request_id")
    if not isinstance(rid, str) or not rid.strip():
        raise ValueError("expected a nonempty request_id string")
    n, out = data.get("input_tokens"), data.get("output_tokens")
    if any(type(v) is not int or v <= 0 for v in (n, out)):
        raise ValueError("input_tokens and output_tokens must be positive integers")
    session, user = data.get("session_id"), data.get("user_id")
    for value in (session, user):
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError("session_id and user_id must be nonempty strings when supplied")
    bucket = data.get("affinity_bucket")
    if bucket is not None and (type(bucket) is not int or not 0 <= bucket < 100_000):
        raise ValueError("affinity_bucket must be an integer in [0, 100000)")
    location = (abs(hash32(user + "-service")) % 10_000) / 10_000 if user else None
    sticky = abs(hash32(session or user)) % 1000 if session or user else None
    if "block_hashes" in data:
        pages = index.pages(data["block_hashes"], n)
        blocks = None
    else:
        pages = array("I")
        blocks = message_blocks(data.get("tools"), data.get("messages"), n)
    return PageRequest(rid, data["arrival_ms"], n, out, pages, location, bucket, sticky), blocks


def _window(records, index, start, duration, warmup):
    rows = []
    estimated = 0
    for req, blocks in sorted(records, key=lambda pair: (pair[0].arrival_ms, pair[0].request_id)):
        if blocks is not None:
            req = replace(req, pages=index.message_pages(blocks, req.input_tokens))
            estimated += 1
        rows.append(req)
    return rows, window_metadata(rows, start, start + duration, warmup, estimated)


def window_metadata(rows, start, end, warmup, estimated):
    """Describe the exact requests that will be replayed, in replay order."""
    fingerprint = hashlib.sha256()
    for req in rows:
        fingerprint.update(_canonical([req.request_id, req.arrival_ms, req.input_tokens, req.output_tokens,
                                       req.user_location, req.affinity_bucket, req.sticky_bucket]))
        fingerprint.update(req.pages)
    measured = [r for r in rows if r.arrival_ms >= start + warmup]
    if not measured:
        raise ValueError(f"no scored requests in [{start + warmup}, {end})")
    return dict(start_ms=start, end_ms=end, fingerprint=fingerprint.hexdigest(),
                requests=len(rows), message_estimates=estimated,
                scored_requests=len(measured), scored_input_tokens=sum(r.input_tokens for r in measured),
                input_tokens=sum(r.input_tokens for r in rows), output_tokens=sum(r.output_tokens for r in rows),
                longest=max(r.input_tokens + r.output_tokens for r in rows),
                present={k: sum(getattr(r, k) is not None for r in rows)
                         for k in ("user_location", "sticky_bucket", "affinity_bucket")})


def load_windows(path: Path, start_ms: int, window_ms: int = WINDOW, warmup_ms: int = WARM, *,
                 windows: int = 1, model=DEFAULT_MODEL, index_path: Path | None = None,
                 estimated_ids: set[str] | None = None):
    """Read unsorted JSONL once. Each window gets its own prefix index and warmup."""
    if type(windows) is not int or windows < 1:
        raise ValueError("windows must be a positive integer")
    if not 0 <= warmup_ms < window_ms:
        raise ValueError("expected 0 <= warmup-ms < window-ms")
    indexes = [PrefixIndex() for _ in range(windows)]
    records = [[] for _ in range(windows)]
    seen = set()
    stop = start_ms + windows * window_ms
    for number, data in trace_records(path, model, index_path, start_ms, stop):
        try:
            arrival = data.get("arrival_ms")
            if type(arrival) not in (int, float) or not math.isfinite(arrival):
                raise ValueError("expected finite arrival_ms")
            if not start_ms <= arrival < stop:
                continue
            i = int((arrival - start_ms) // window_ms)
            row, blocks = _request(data, indexes[i])
            if row.request_id in seen:
                raise ValueError("duplicate request_id")
            seen.add(row.request_id)
            if estimated_ids is not None and blocks is not None:
                estimated_ids.add(row.request_id)
            records[i].append((row, blocks))
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"invalid trace at line {number}: {exc}") from None
    return [_window(records[i], indexes[i], start_ms + i * window_ms, window_ms, warmup_ms)
            for i in range(windows)]

"""Stream access logs locally. Keep just the fields needed by W1 replay."""
from __future__ import annotations

import gzip
import json
import math
from pathlib import Path
import warnings

from tools.trace import trace_file

DEFAULT_MODEL = "qwen3-coder-plus"
PARTITION_MS = 600_000


def _open(path):
    return gzip.open(path, "rb") if path.suffix == ".gz" else path.open("rb")


def _object(value):
    """Some exporters JSON-encode the request and response envelopes twice."""
    for _ in range(3):
        if not isinstance(value, (str, bytes)):
            break
        value = json.loads(value)
    return value if isinstance(value, dict) else {}


def _number(value):
    if isinstance(value, str) and value.isascii() and value.isdecimal():
        return int(value)
    if type(value) is int or (type(value) is float and value.is_integer()):
        return int(value)
    return None


def _header(attrs, field):
    # Match case-insensitively and allow deployment-specific header prefixes.
    for name, value in attrs.items():
        if name.lower() == field or name.lower().endswith("-" + field):
            if isinstance(value, str) and value.strip():
                return value
    return None


def _is_access_log(row):
    return "arrival_ms" not in row and ("request_params" in row or "status_code" in row)


def _access(row, model):
    if str(row.get("status_code")) != "1000":
        return None
    req = _object(row.get("request_params"))
    payload = _object(req.get("payload"))
    inp = _object(payload.get("input"))
    attrs = _object(_object(req.get("header")).get("attributes"))
    if (row.get("request_model") or inp.get("model") or attrs.get("model")) != model:
        return None
    ready = _number(_header(attrs, "requestreadytime"))
    reply = _object(_object(row.get("response_params")).get("payload"))
    usage = _object(reply.get("usage")) or _object(_object(reply.get("output")).get("usage"))
    n = _number(usage.get("input_tokens", usage.get("prompt_tokens")))
    out = _number(usage.get("output_tokens", usage.get("completion_tokens")))
    if ready is None or min(n or 0, out or 0) <= 0:
        return None
    if not inp.get("messages") or not row.get("request_id"):
        raise ValueError("missing messages or request ID")
    bucket = _number(_header(attrs, "session-affinity-bucket-id"))
    params = _object(payload.get("parameters"))
    return dict(request_id=row.get("request_id"), arrival_ms=ready, input_tokens=n,
                output_tokens=out, messages=inp.get("messages"), tools=inp.get("tools") or params.get("tools"),
                session_id=_header(attrs, "sessionid"), user_id=_header(attrs, "euid"),
                affinity_bucket=bucket if bucket is not None and 0 <= bucket < 100_000 else None)


def resolve_trace(path: Path, start_ms: int | None, window_ms: int, *, model=DEFAULT_MODEL):
    """Use the log partition's time for the origin, never for request arrivals."""
    path = trace_file(path)
    if window_ms <= 0:
        raise ValueError("window-ms must be positive")
    if start_ms is not None:
        return path, start_ms
    # The source partition starts at 10:30. Rounding it to a 20-minute
    # replay boundary would silently discard the second half of the trace.
    alignment = min(window_ms, PARTITION_MS)
    with _open(path) as source:
        for line in source:
            try:
                row = _object(line)
                arrival = row.get("arrival_ms")
                if _is_access_log(row):
                    stamp = _number(row.get("__time__"))
                    if stamp is not None:
                        arrival = stamp * 1000
                    else:
                        arrival = (_access(row, model) or {}).get("arrival_ms")
                if type(arrival) in (int, float) and math.isfinite(arrival):
                    return path, math.floor(arrival) // alignment * alignment
            except (ValueError, OverflowError, RecursionError):
                break
    raise ValueError("cannot infer the first replay window; supply --start-ms")


def _index(path, model, start, end):
    """A local line index is optional. Always verify selected records against the log."""
    lines = {}
    with _open(path) as source:
        for number, line in enumerate(source, 1):
            try:
                item = _object(line)
                if item.get("model") != model or str(item.get("status")) != "1000":
                    continue
                ready = _number(item.get("ready_ms"))
                n, out = _number(item.get("input_tokens")), _number(item.get("output_tokens"))
                if ready is None or not start <= ready < end or min(n or 0, out or 0) <= 0:
                    continue
                pos = _number(item.get("source_line"))
                if not pos or pos < 1 or pos in lines:
                    raise ValueError
                lines[pos] = (item["request_id"], ready, n, out)
            except (KeyError, ValueError, RecursionError):
                raise ValueError(f"invalid index at line {number}") from None
    if not lines:
        raise ValueError("index has no matching records in the requested windows")
    return lines


def records(path, model, index_path, start, end):
    """Accept normalized JSONL or an access log with nested request/response payloads."""
    selected = _index(index_path, model, start, end) if index_path else None
    access_log = None
    skipped = 0
    with _open(path) as source:
        for number, line in enumerate(source, 1):
            if selected is not None and number not in selected:
                continue
            try:
                row = _object(line)
                if access_log is None:
                    access_log = _is_access_log(row)
                if access_log:
                    row = _access(row, model)
            except (ValueError, RecursionError):
                # Mixed-model access logs may contain malformed request envelopes.
                # Never discard a record selected by an index or a normalized row.
                if access_log and selected is None:
                    skipped += 1
                    continue
                raise ValueError(f"invalid trace at line {number}") from None
            if selected is not None:
                fields = ("request_id", "arrival_ms", "input_tokens", "output_tokens")
                if not row or selected.pop(number) != tuple(row.get(field) for field in fields):
                    raise ValueError(f"trace and index disagree at line {number}")
            if row is not None:
                yield number, row
            if selected is not None and not selected:
                return
    if selected:
        raise ValueError("trace ended before all indexed records were read")
    if skipped:
        warnings.warn(f"Skipped {skipped} malformed access-log records", stacklevel=2)

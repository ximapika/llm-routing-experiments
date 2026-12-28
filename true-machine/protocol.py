"""Bounded JSON frames over authenticated, private LAN sockets, never pickle."""
from __future__ import annotations

import json
import os
from pathlib import Path
import socket


def tune(channel):
    with socket.socket(fileno=os.dup(channel.fileno())) as sock:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)


def send(channel, kind, **data):
    frame = json.dumps(dict(kind=kind, **data), allow_nan=False, separators=(",", ":"))
    channel.send_bytes(frame.encode())


def receive(channel):
    frame = json.loads(channel.recv_bytes(8 << 20))
    if not isinstance(frame, dict) or not isinstance(frame.get("kind"), str):
        raise ValueError("bad wire message")
    return frame


def save(path: Path, obj):
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)

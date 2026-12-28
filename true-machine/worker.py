"""One remote TP8 worker. Receive admitted requests and report real V1 steps."""
from __future__ import annotations

import argparse
import json
from multiprocessing.connection import Client
import os
from pathlib import Path
from time import monotonic, sleep

from protocol import receive, save, send, tune


def serve(engine, conn):
    """Send additions and completed iterations in order without per-token ACK waits."""
    run = None
    seq = 0
    while True:
        if not engine.active and not conn.poll(600 if run is not None else 2400):
            raise TimeoutError("idle coordinator timeout")
        if conn.poll():
            msg = receive(conn)
            kind = msg["kind"]
            if kind == "stop":
                return
            if kind == "reset":
                if engine.active:
                    raise RuntimeError("reset before drain")
                engine.reset()
                run, seq = msg["run"], 0
                send(conn, "reset", run=run, **engine.snapshot())
                continue
            if run is None or msg["run"] != run or kind != "add":
                raise ValueError("unknown or stale request")
            engine.add(msg["id"], msg["prompt"], msg["output"])
            send(conn, "added", run=run, id=msg["id"], **engine.snapshot())
            continue
        if engine.active:
            seq += 1
            report = engine.step()
            send(conn, "step", seq=seq, run=run, **report)


def connect(job):
    end = monotonic() + 2400
    while not (job / "endpoint.json").is_file():
        if (job / "stop").exists() or monotonic() > end:
            raise TimeoutError("no coordinator")
        sleep(1)
    target = json.loads((job / "endpoint.json").read_text())
    channel = Client((target["host"], target["port"]), authkey=(job / "cluster.key").read_bytes())
    tune(channel)
    return channel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job", type=Path)
    ap.add_argument("rank", type=int)
    args = ap.parse_args()
    job, rank = args.job.resolve(), args.rank
    from vllm_steps import Engine
    engine = Engine(os.environ["MODEL"])
    try:
        print("TP ready", rank, engine.info, flush=True)
        audit = engine.probe()
        save(job / f"probe-{rank}.json", dict(info=engine.info, probe=audit))
        print("probe passed", rank, flush=True)
        with connect(job) as channel:
            send(channel, "online", rank=rank, info=engine.info)
            try:
                serve(engine, channel)
            except Exception as exc:
                send(channel, "error", error=repr(exc))
                raise
    finally:
        engine.close()


if __name__ == "__main__":
    main()

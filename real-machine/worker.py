"""One remote TP8 worker. Receive admitted requests and report real V1 steps."""
from __future__ import annotations

import argparse
import json
from multiprocessing.connection import Client
import os
from pathlib import Path
from time import monotonic, sleep

from protocol import receive, save, send, tune


def serve(engine, conn, bank=None, *, prefill_only=False):
    """Send additions and completed iterations in order without per-token ACK waits."""
    run = None
    seq = 0
    epoch = None
    used_epochs = set()
    while True:
        # Idle workers may have no traffic for an entire drain. Block in
        # receive until the next command or EOF rather than timing out.
        if not engine.active or conn.poll():
            msg = receive(conn)
            kind = msg["kind"]
            if kind == "stop":
                return
            if kind == "reset":
                if engine.active:
                    raise RuntimeError("reset before drain")
                if bank is not None:
                    # The first-page namespace also isolates LMCache, which
                    # vLLM's own reset_prefix_cache() does not clear.
                    epoch = msg["epoch"]
                    if type(epoch) is not int or not 0 <= epoch < 512 or epoch in used_epochs:
                        raise ValueError("Expected a fresh prompt namespace")
                    used_epochs.add(epoch)
                engine.reset()
                run, seq = msg["run"], 0
                send(conn, "reset", run=run, epoch=epoch, window=msg.get("window"), **engine.snapshot())
                continue
            if run is None or msg["run"] != run or kind != "add":
                raise ValueError("unknown or stale request")
            if prefill_only and msg["output"] != 1:
                raise ValueError("W2 requires exactly one output token per request")
            prompt = bank.prompt(msg["id"], epoch) if bank is not None else msg["prompt"]
            if isinstance(getattr(bank,"package",None), str) and prompt[0] != 132000 + 2*epoch:
                raise RuntimeError("Incorrect single-window KV namespace")
            engine.add(msg["id"], prompt, msg["output"])
            send(conn, "added", run=run, id=msg["id"], **engine.snapshot())
            continue
        if engine.active:
            seq += 1
            report = engine.step()
            send(conn, "step", seq=seq, run=run, **report)
            if not report["scheduled"] and not report["emitted"]:
                sleep(0.001)  # avoid a busy spin during a KV wait


def connect(job):
    end = monotonic() + 7200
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
    bank = None
    prefill_only = bool(os.environ.get("W2_DATA"))
    if prefill_only:
        if os.environ.get("W1_DATA"):
            raise ValueError("Specify only one of W1_DATA and W2_DATA")
        from w2_input import TokenBank
        bank = TokenBank(os.environ["W2_DATA"])
    elif os.environ.get("W1_DATA"):
        from w1_input import TokenBank
        bank = TokenBank(os.environ["W1_DATA"])
    from vllm_steps import Engine
    engine = Engine(os.environ["MODEL"])
    try:
        if bank is not None:
            engine.info["package"] = bank.package
        print("TP ready", rank, engine.info, flush=True)
        audit = engine.probe(prefill_only=prefill_only)
        save(job / f"probe-{rank}.json", dict(info=engine.info, probe=audit))
        print("probe passed", rank, flush=True)
        with connect(job) as channel:
            send(channel, "online", rank=rank, info=engine.info)
            try:
                serve(engine, channel, bank, prefill_only=prefill_only)
            except Exception as exc:
                send(channel, "error", error=repr(exc))
                raise
    finally:
        engine.close()


if __name__ == "__main__":
    main()

"""Two routing levels on one controller, one independent TP8 worker per rank."""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import asdict
import ipaddress
from multiprocessing.connection import Listener, wait
import os
from pathlib import Path
import signal
import sys
from time import monotonic_ns

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cases import DEFAULT, build, config, preset
from live_policy import Router
from protocol import receive, save, send, tune
from simulate import _job, summarize


def reconcile(r, loads, in_flight):
    """Check raw V1 counters against the coordinator including in-transit admissions."""
    count, total = len(in_flight), sum(in_flight.values())
    observed = dict(running=r["running"] + count, tokens=r["tokens"] + total,
                    prefilling=r["prefills"] + count, prefill_tokens=r["prefill_tokens"] + total)
    if any(v != loads[k] for k, v in observed.items()):
        raise RuntimeError(f"Engine report mismatch: {observed} vs {loads}")
    if not (0 <= r["waiting"] <= r["running"] and 0 <= r["gpu_kv_usage"] <= 1):
        raise RuntimeError(f"Invalid engine counters {r}")


def trial(name, seed, cfg, channels, *, inputs=None):
    workload, traffic, batching = preset(name)
    cases, prompts = build(workload) if inputs is None else inputs
    router = Router(cfg, traffic, batching, seed)
    to_send = deque(cases)
    sent = {lane: {} for lane in channels}
    where = {conn: lane for lane, conn in channels.items()}
    reports = []
    finished = 0
    for conn in where:
        send(conn, "reset", run=name)
    for conn, lane in where.items():
        if not conn.poll(60):
            raise TimeoutError("worker reset")
        r = receive(conn)
        if r["kind"] != "reset" or r["run"] != name:
            raise RuntimeError(r)
        reconcile(r, router.snapshot(*lane), {})

    origin = monotonic_ns()
    def now():
        return (monotonic_ns() - origin) / 1e6

    def dispatch(t):
        for s, e, j in router.drain(t):
            k = j.req.request_id
            sent[s, e][k] = j.req.input_tokens
            send(channels[s, e], "add", run=name, id=k, prompt=prompts[k], output=j.req.output_tokens)

    while finished < len(cases):
        t = now()
        if t > 300_000:
            raise TimeoutError(f"Unfinished {name}: {finished} of {len(cases)}")
        wake = router.next_wakeup(t)
        due = min(to_send[0].arrival_ms if to_send else float("inf"), wake)
        ready = wait(list(where), min(60., max(0., (due-t)/1000)))
        if not ready and due == float("inf"):
            raise TimeoutError("all engines silent")
        for conn in ready:
            lane = where[conn]
            r = receive(conn)
            t = now()
            if r["kind"] == "error" or r["run"] != name:
                raise RuntimeError(r)
            if r["kind"] == "added":
                del sent[lane][r["id"]]
            elif r["kind"] == "step":
                if r["preempted"]:
                    raise RuntimeError("V1 preemption is outside the simulator model")
                started = {k: max(router.jobs[k].admitted, t - r["step_ms"])
                           for k in r["prefill_ids"] if router.jobs[k].prefill_start is None}
                done = router.step(*lane, r["emitted"], t, cached=r["cached"],
                                   started=started, finished=r["finished"], seq=r["seq"])
                finished += len(done)
            else:
                raise RuntimeError(r)
            # Check the engine counters before the next pull. No simulated
            # durations or cache hits participate in a live routing decision.
            snapshot = router.snapshot(*lane)
            reconcile(r, snapshot, sent[lane])
            reports.append(dict(service=lane[0], engine=lane[1], received_ms=t, loads=snapshot,
                                in_flight=len(sent[lane]), **r))
            if r["kind"] == "step":
                dispatch(t)
        if wake <= now():
            dispatch(now())
        if to_send and to_send[0].arrival_ms <= now():
            t = now()
            router.arrive(to_send.popleft(), t)
            dispatch(t)
    if any(sent.values()) or to_send:
        raise RuntimeError("Unacknowledged dispatch")
    router.assert_drained()
    jobs = [_job(j) for j in router.jobs.values()]
    return dict(config=asdict(cfg), traffic=traffic, batching=batching, seed=seed,
                jobs=jobs, decisions=router.decisions, diagnostics=router.diagnostics,
                reports=reports, metrics=summarize(jobs))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("job", type=Path)
    parser.add_argument("--host", required=True, help="private node IPv4 address")
    parser.add_argument("--services", type=int, default=2)
    parser.add_argument("--engines", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--repeats", type=int, default=1, choices=range(1,11))
    parser.add_argument("--cases", nargs="+", default=DEFAULT)
    args = parser.parse_args()
    host, job = ipaddress.IPv4Address(args.host), args.job.resolve()
    if not host.is_private or host.is_unspecified or host.is_multicast:
        parser.error("a specific private interface is required")
    for name in args.cases:
        build(preset(name)[0])
    if len(set(args.cases)) != len(args.cases):
        parser.error("duplicate cases")
    cfg = config(args.services, args.engines)
    channels, info = {}, {}
    key = os.urandom(32)
    with (job / "cluster.key").open("xb") as f:
        f.write(key)
    deadline = monotonic_ns() + 2400 * 10**9
    def expired(*unused):
        for rank in range(args.services * args.engines):
            if (job / f"{rank}.status").exists():
                raise RuntimeError(f"Rank {rank} exited before all engines joined")
        if monotonic_ns() >= deadline:
            raise TimeoutError("cluster did not assemble")
        signal.alarm(10)
    signal.signal(signal.SIGALRM, expired)
    try:
        signal.alarm(10)
        with Listener((str(host), 0), backlog=16, authkey=key) as listener:
            save(job / "endpoint.json", dict(host=str(host), port=listener.address[1]))
            print("waiting for TP workers", flush=True)
            while len(channels) < args.services*args.engines:
                conn = listener.accept()
                tune(conn)
                hello = receive(conn)
                rank = hello["rank"]
                lane = divmod(rank, args.engines)
                if hello["kind"] != "online" or not 0 <= lane[0] < args.services or lane in channels:
                    conn.close()
                    raise RuntimeError("Unexpected worker")
                channels[lane] = conn
                info[rank] = hello["info"]
                print("worker ready", lane, info[rank]["gpu_kv_tokens"], flush=True)
        signal.alarm(0)
        save(job / "engines.json", info)
        channels = dict(sorted(channels.items()))
        for index in range(1, args.repeats+1):
            for name in args.cases:
                result = trial(name, args.seed, cfg, channels)
                filename = name if index == 1 else f"{name}.round{index}"
                save(job / f"{filename}.json", result)
                print(filename, result["metrics"], flush=True)
    finally:
        signal.alarm(0)
        (job / "stop").touch()
        for channel in channels.values():
            try:
                send(channel, "stop")
            except OSError:
                pass
            channel.close()
        (job / "cluster.key").unlink(missing_ok=True)


if __name__ == "__main__":
    os.umask(0o077)
    main()

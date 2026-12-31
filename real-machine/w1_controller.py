"""Persistent 12-engine A100 W1 controller. Each (policy, window) starts at most once."""
from __future__ import annotations

import argparse
from collections import Counter, deque
import csv
from dataclasses import asdict, dataclass, replace
import gc
import ipaddress
import json
from multiprocessing.connection import Listener, wait
import os
from pathlib import Path
import sys
from time import monotonic, sleep, time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.update(LLM_ROUTING_HBM_MIB="81920", LLM_ROUTING_GPU_KV_TOKENS="322816")
from cases import config, policy
from coordinator import reconcile
from live_policy import Router
from protocol import receive, save, send, tune
from simulate import _job
from simulator.constants import HBM_PAGES, KV_BYTES, PAGE
from simulator.policies import engine, service
import w1_input
from w1_input import (COHORT, MASK_SHA256, OFFSET_MS, PACKAGE_SHA256, SAMPLE, WARMUP_MS, WINDOW_MS,
                      load_window, package_info)

SEED = 7
HOST_GIB = 512
REFERENCE = ROOT.parent / "outputs/a100-w1-kv80-15min-20261229-samples/seed7_all56.csv"
FIRST = ("Cache-Cache", "Weighted-Fixed", "Balanced-Cache", "Pure-Cache", "User-Cache",
         "Weighted-Cache", "Cache-Fixed", "Length-Cache", "Cache-Dynamic", "Cache-Sticky",
         "Length-Dynamic", "Cache-Batch", "Cache-Isolated")


@dataclass(frozen=True)
class Replay:
    """The controller shares transport and drain logic across W1 and W2."""
    workload: str
    inputs: object
    router: type
    seed: int
    length_routing: dict | None = None


W1 = Replay("w1", w1_input, Router, SEED)


def order():
    with REFERENCE.open(encoding="utf-8-sig") as stream:
        rows = [r for r in csv.DictReader(stream)
                if int(r["sample"]) == SAMPLE and int(r["seed"]) == SEED]
    pairs = {r["service"]+"-"+r["engine"]: float(r["ttft_p90_ms"]) for r in rows}
    if len(pairs) != len(rows) or len(rows) != 56 or not set(FIRST) <= pairs.keys():
        raise ValueError("Invalid A100 W1 comparable matrix")
    return [*FIRST, *sorted(pairs.keys()-set(FIRST), key=pairs.get)]


def write_line(stream, value):
    stream.write(json.dumps(value, allow_nan=False, separators=(",",":"))+"\n")


def trial(folder, window, epoch, cfg, rows, channels, package=PACKAGE_SHA256, *, replay=W1):
    label = folder.name
    run = f"{label}/w{window}"
    first, second = label.split("-")
    traffic, batching = policy(first,service.LABELS), policy(second,engine.LABELS)
    inputs = replay.inputs
    router = replay.router(cfg, traffic, batching, replay.seed, warmup_ms=inputs.WARMUP_MS)
    pending = deque(rows)
    where = {conn:lane for lane,conn in channels.items()}
    sent = {lane:{} for lane in channels}
    stats = Counter()
    peak = {}
    preemptions, external, recomputed = Counter(), Counter(), Counter()
    resets = {}
    for conn in where:
        send(conn,"reset",run=run,epoch=epoch,window=window)
    for conn,lane in where.items():
        r = receive(conn)
        if (r["kind"] != "reset" or r["run"] != run or
                r["epoch"] != epoch or r["window"] != window):
            raise RuntimeError(r)
        reconcile(r,router.snapshot(*lane),{})
        resets[f"{lane[0]}-{lane[1]}"] = r

    def now():
        return (monotonic()-origin)*1000

    def dispatch(t):
        for sid,eid,j in router.drain(t):
            k = j.req.request_id
            sent[sid,eid][k] = j.req.input_tokens
            send(channels[sid,eid],"add",run=run,id=k,output=j.req.output_tokens)

    folder.mkdir(exist_ok=True)
    marker = folder/f"w{window}.started"
    with marker.open("x") as stream:
        write_line(stream,dict(start=time(),run=run,epoch=epoch))
    print("starting",run,epoch,flush=True)
    with (folder/f"w{window}.jsonl").open("x",buffering=2**20) as log:
        origin = monotonic()
        progress = 10000
        last = {lane:0. for lane in channels}
        while stats["finished"] < len(rows):
            t = now()
            # TPS deadlines can have elapsed while handling a worker report.
            wake = router.next_wakeup(router._now)
            due = min(pending[0].arrival_ms if pending else float("inf"),wake,progress)
            for conn in wait(list(where),max(0,(due-t)/1000)):
                lane = where[conn]
                r = receive(conn)
                t = now()
                if r["kind"] == "error" or r["run"] != run:
                    raise RuntimeError((lane,r))
                if r["kind"] == "added":
                    del sent[lane][r["id"]]
                    last[lane] = t
                elif r["kind"] == "step":
                    stats["steps"] += 1
                    if replay.workload == "w2":
                        stats["decode_steps"] += bool(r["decode_ids"])
                    stats["multi_prefill"] += len(r["prefill_ids"]) > 1
                    stats["empty_steps"] += not r["scheduled"]
                    stats["outputs"] += len(r["emitted"])
                    stats["preemptions"] += len(r["preempted"])
                    preemptions.update(r["preempted"])
                    external.update(r.get("external",{}))
                    recomputed.update(r.get("recomputed",{}))
                    if r["scheduled"]:
                        last[lane] = t
                    started = {k:max(router.jobs[k].admitted,t-r["step_ms"])
                               for k in r["prefill_ids"] if router.jobs[k].prefill_start is None}
                    done = router.step(*lane,r["emitted"],t,cached=r["cached"],started=started,
                                       finished=r["finished"],seq=r["seq"])
                    stats["finished"] += len(done)
                else:
                    raise ValueError(r["kind"])
                loads = router.snapshot(*lane)
                try:
                    reconcile(r,loads,sent[lane])
                except RuntimeError as exc:
                    stats["mismatches"] += 1
                    if stats["mismatches"] <= 3:
                        print("ledger",lane,exc,flush=True)
                key = f"{lane[0]}-{lane[1]}"
                peak[key] = max(peak.get(key,0),r["gpu_kv_usage"])
                stats["max_waiting"] = max(stats["max_waiting"],r["waiting"])
                write_line(log,dict(service=lane[0],engine=lane[1],received_ms=t,
                                    loads=loads,in_flight=len(sent[lane]),**r))
                if r["kind"] == "step":
                    dispatch(t)
            if wake <= now():
                dispatch(now())
            while pending and pending[0].arrival_ms <= now():
                t = now()
                req = pending.popleft()
                router.arrive(req,t)
                dispatch(t)
                write_line(log,dict(kind="arrival",id=req.request_id,received_ms=t,
                                    planned_ms=req.arrival_ms,**router.decisions[req.request_id]))
            t = now()
            if t >= progress:
                log.flush()
                slow = [lane for lane in channels if router.snapshot(*lane)["running"]
                        and t-last[lane] > 120000]
                info = dict(run=run,elapsed=round(t/1000,2),received=len(router.jobs),
                            planned=len(rows),stalled=slow,peak=peak,stats=dict(stats),
                            host_tokens=sum(external.values()),recomputed=sum(recomputed.values()))
                save(folder.parent/"progress.json",info)
                print(run,info["elapsed"],len(router.jobs),dict(stats),slow,flush=True)
                progress = t+10000
        router.assert_drained()
        if pending or any(sent.values()) or stats["outputs"] != sum(r.output_tokens for r in rows):
            raise RuntimeError("Incomplete dispatch or output count")
    jobs = [dict(_job(j),planned_ms=j.req.arrival_ms,preemptions=preemptions[k],
                 external=external[k],recomputed=recomputed[k]) for k,j in router.jobs.items()]
    result = dict(traffic=traffic,batching=batching,seed=replay.seed,window=window,epoch=epoch,
                  config=asdict(cfg),warmup_ms=inputs.WARMUP_MS,offset_ms=inputs.OFFSET_MS,host_gib=HOST_GIB,
                  end_ms=inputs.WINDOW_MS,package=package,sample=inputs.SAMPLE,mask=inputs.MASK_SHA256,resets=resets,
                  stats=dict(stats),peak=peak,jobs=jobs,diagnostics=router.diagnostics)
    if replay.workload == "w2":
        result["workload"] = replay.workload
    if replay.length_routing is not None:
        result["length_routing"] = replay.length_routing
    save(folder/f"w{window}.decisions.json",router.decisions)
    save(folder/f"w{window}.json",result)
    print("completed",run,round(now()/1000,2),flush=True)


def serve(job,host,windows,cfg,package, *, replay=W1, labels=None, before_window=None,
          results_dir="results15", replay_by_label=None):
    channels, info = {}, {}
    key = os.urandom(32)
    with (job/"cluster.key").open("xb") as stream:
        stream.write(key)
    try:
        with Listener((host,0),backlog=32,authkey=key) as listener:
            save(job/"endpoint.json",dict(host=host,port=listener.address[1]))
            while len(channels) < 12:
                conn = listener.accept()
                tune(conn)
                hello = receive(conn)
                rank = hello["rank"]
                if hello["kind"] != "online" or rank not in range(12) or rank in info:
                    conn.close()
                    raise RuntimeError("Unexpected rank")
                channels[divmod(rank,cfg.engines_per_service)] = conn
                info[rank] = hello["info"]
                print("online",rank,info[rank]["gpu_kv_tokens"],flush=True)
        save(job/"engines.json",info)
        uuids = set()
        for rank,device in info.items():
            with (job/f"gpu-{rank}.csv").open() as f:
                uuids.update(row[1].strip() for row in csv.reader(f))
            if (device.get("package") != package or
                    device["host_kv"]["gib_per_engine"] != HOST_GIB or device["gpu_kv_tokens"] < 163840
                    or device["lmcache"] != "0.3.7" or device["model_config_sha256"] !=
                    "0ecd5d6fe6f2db6739e4e36ab06b88ebe7bd013ef31b9583f43796059a2b23a4"):
                raise RuntimeError((rank,device))
        if len(uuids) != 96:
            raise RuntimeError("Duplicate GPUs")
        channels = dict(sorted(channels.items()))
        root = job.parent.parent/results_dir
        root.mkdir(exist_ok=True)
        for i,label in enumerate(order() if labels is None else labels):
            for window,rows in enumerate(windows):
                folder = root/label
                if (folder/f"w{window}.json").exists():
                    continue
                while (job/"pause").exists():
                    sleep(3)
                if (job/"finish").exists():
                    return
                if before_window is not None:
                    before_window(job, cfg, rows, channels, package)
                    if (job/"finish").exists():
                        return
                if (folder/f"w{window}.started").exists():
                    print("skipping previously started window",label,window,flush=True)
                    continue
                gc.collect()
                epoch, current = (replay_by_label[label] if replay_by_label is not None
                                  else (len(windows)*i+window, replay))
                trial(folder,window,epoch,cfg,rows,channels,package,replay=current)
        save(job/"finished.json",dict(end=time()))
    finally:
        (job/"stop").touch()
        for conn in channels.values():
            try:
                send(conn,"stop")
            except OSError:
                pass
            conn.close()
        (job/"cluster.key").unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("job",type=Path)
    parser.add_argument("--host",required=True)
    args = parser.parse_args()
    if not ipaddress.IPv4Address(args.host).is_private:
        parser.error("Use an internal address")
    host_pages = (HOST_GIB * 2**30) // (PAGE * KV_BYTES)
    cfg = replace(config(3,4),token_limit=322816,multi_prefill=True,
                  cache_tokens=(HBM_PAGES + host_pages) * PAGE)
    if HBM_PAGES * PAGE != cfg.token_limit or cfg.cache_tokens != 1750656:
        raise ValueError("A100 capacity must be set before imports")
    data = os.environ["W1_DATA"]
    info, package = package_info(data)
    windows = [load_window(data,i,SEED) for i in range(len(info["profiles"][0]["windows"]))]
    save(args.job/"plan.json",dict(order=order(),config=asdict(cfg),seed=SEED,package=package,
                                   host_gib=HOST_GIB,offset_ms=OFFSET_MS,rate=1.0,retained=0.8,
                                   source_windows=info["profiles"][0]["windows"],warmup_ms=WARMUP_MS,
                                   end_ms=WINDOW_MS,mask=MASK_SHA256,sample=SAMPLE,cohort=COHORT))
    serve(args.job,args.host,windows,cfg,package)


if __name__ == "__main__":
    os.umask(0o077)
    main()

"""Verify recorded dispatches and compare to an independent H20 native replay."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import asdict, replace
import json
from math import ceil
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cases import DEFAULT, build, config, preset
from audit import audit_dispatch
from coordinator import reconcile
from protocol import save
from simulate import load_model, simulate, summarize
from vllm_steps import CONFIG


def load(path):
    return json.loads(path.read_text())


def write(path, rows):
    with path.open("w", newline="") as stream:
        table = csv.DictWriter(stream, fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)


def verify(live):
    """Independently check raw frames, order, chunk lengths and load counters."""
    by_id = {j["request_id"]: j for j in live["jobs"]}
    emitted, positions, sequences, seen = Counter(), Counter(), Counter(), set()
    pending = {}
    held = Counter()
    for frame in live["reports"]:
        lane = (frame["service"], frame["engine"])
        at = frame["received_ms"]
        def check(k):
            j = by_id[k]
            assert (j["service"], j["engine"]) == lane
            assert j["arrival"] <= j["admitted"] <= at <= j["finish"]
        if frame["kind"] == "added":
            k = frame["id"]
            check(k)
            assert k not in seen
            seen.add(k)
            pending[k] = lane
        else:
            assert frame["kind"] == "step" and not frame["preempted"]
            sequences[lane] += 1
            assert frame["seq"] == sequences[lane]
            assert set(frame["scheduled"]) == set(frame["prefill_ids"]+frame["decode_ids"])
            assert sum(frame["scheduled"].values()) <= 8192
            assert set(frame["emitted"]) <= set(frame["scheduled"])
            for k, width in frame["scheduled"].items():
                check(k)
                assert pending[k] == lane
                j = by_id[k]
                ctx = frame["contexts"][k]
                if not positions[k]:
                    positions[k] = j["reused"]
                assert ctx == positions[k] and width >= 1
                positions[k] += width
                if k in frame["decode_ids"]:
                    assert emitted[k] and width == 1
                else:
                    assert not emitted[k] and positions[k] <= j["input_tokens"]
                if k in frame["emitted"]:
                    assert frame["emitted"][k] == 1
                    assert positions[k] == j["input_tokens"] + emitted[k]
                    if not emitted[k]:
                        assert j["reused"] == frame["cached"][k] and j["first"] == at
                    emitted[k] += 1
                if k in frame["finished"]:
                    assert j["finish"] == at and j["output_tokens"] == emitted[k]
                    del pending[k]
        running = [k for k, v in pending.items() if v == lane]
        prefills = [k for k in running if not emitted[k]]
        assert (frame["running"], frame["tokens"], frame["prefills"], frame["prefill_tokens"]) == (
            len(running), sum(by_id[k]["input_tokens"] + emitted[k] for k in running),
            len(prefills), sum(by_id[k]["input_tokens"] for k in prefills))
        # Check reservations which were not yet acknowledged by the worker.
        sent = {k:j["input_tokens"] for k,j in by_id.items() if (j["service"],j["engine"])==lane
                and j["admitted"] < at and k not in seen}
        assert len(sent) == frame["in_flight"]
        reconcile(frame, frame["loads"], sent)
        held[lane] = max(held[lane], frame["gpu_kv_usage"])
    assert not pending and seen == by_id.keys() and summarize(live["jobs"]) == live["metrics"]
    assert all(emitted[k] == j["output_tokens"] for k,j in by_id.items())
    return dict(steps=sum(sequences.values()), reports=len(live["reports"]),
                lanes=len(sequences), outputs=sum(emitted.values()),
                peak_kv_pct=100*max(held.values()), in_flight=sum(r["in_flight"]>0 for r in live["reports"]))


def compare_steps(live, model):
    prev, samples = {}, []
    clock = model.new_clock()
    for r in live["reports"]:
        if r["kind"] != "step":
            continue
        lane = r["service"], r["engine"]
        start = r["received_ms"] - r["step_ms"]
        ps, ds = r["prefill_ids"], r["decode_ids"]
        kind = ("multi_prefill" if len(ps)>1 else "mixed" if ps and ds else "prefill" if ps else "decode")
        idle = bool(ps and not ds and start-prev.get(lane, -1000) >= 500)
        prev[lane] = r["received_ms"]
        q = sum(r["scheduled"][k] for k in ps)
        c = sum(r["contexts"][k] for k in ps)
        ctx = tuple(r["contexts"][k] for k in ds)
        parts = tuple((r["scheduled"][k], r["contexts"][k]) for k in ps)
        wall = clock.predict_batch(parts, ctx, idle)[0]
        samples.append(dict(service=lane[0],engine=lane[1],seq=r["seq"],kind=kind,
                            q=q,c=c,decode_batch=len(ds),decode_kv=sum(ctx),real_ms=r["step_ms"],
                            predicted_ms=wall,ape=abs(100*(wall/r["step_ms"]-1)) if wall else None))
    return samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trial", type=Path)
    ap.add_argument("--source", required=True, type=Path)
    ap.add_argument("--profiles", required=True, type=Path)
    ap.add_argument("--strict", action="store_true", help="call 94-layer reference for every new shape")
    ap.add_argument("--multi-prefill", action="store_true",
                    help="Use shared prefill steps for simulation and save to paired-multi")
    ap.add_argument("--cases",nargs="+",default=DEFAULT)
    ap.add_argument("--repeats",type=int,default=1,choices=range(1,11))
    args = ap.parse_args()
    if not __debug__:
        raise RuntimeError("Run verification without -O")
    job = args.trial
    hardware = load(job/"engines.json")
    assert sorted(map(int,hardware)) == list(range(4))
    uuids = set()
    manifest = load(args.profiles/"graph_raw/graph/manifest.json")
    for rank, info in hardware.items():
        assert info["vllm"] == "0.10.2" and info["config"] == CONFIG == manifest["engine_args"]
        assert info["model_config_sha256"] == manifest["config_sha256"]
        assert info["gpu_kv_tokens"] > 0
        assert info["gpus"] == ["NVIDIA H20"]*8
        with (job/f"gpu-{rank}.csv").open() as f:
            uuids.update(row[1].strip() for row in csv.reader(f))
        p = load(job/f"probe-{rank}.json")
        assert p["info"] == info and p["probe"]["cached"] == {"cold":0,"repeat":8192,"shared":1024}
    assert len(uuids) == 32
    out = job/("paired-multi" if args.multi_prefill else "paired")
    out.mkdir(exist_ok=True)
    report = {}
    with TemporaryDirectory() as fit:
        model = load_model(fit, profiles=args.profiles, source=args.source, accelerated=not args.strict)
        for item in ("native_fit.json","consistency.json"):
            if (Path(fit)/item).is_file():
                save(out/item, load(Path(fit)/item))
        schedule = [(index, name) for index in range(1, args.repeats+1) for name in args.cases]
        for index, name in schedule:
            filename = name if index == 1 else f"{name}.round{index}"
            path = job / f"{filename}.json"
            case, traffic, batching = preset(name)
            live = load(path)
            cfg = config()
            # Older live captures predate the simulator-only batching flag.
            assert json.loads(json.dumps(asdict(cfg))) == dict(live["config"], multi_prefill=False)
            assert traffic == live["traffic"] and batching == live["batching"]
            checks = verify(live)
            source, _ = build(case)
            # Realized arrival times remove client clock jitter from the paired replay.
            arrivals = {j["request_id"]:j["arrival"] for j in live["jobs"]}
            requests = [replace(r,arrival_ms=arrivals[r.request_id]) for r in source]
            assert sum(r.input_tokens+r.output_tokens+16 for r in requests) < min(
                h["gpu_kv_tokens"] for h in hardware.values())
            checks["matched_given_events"] = audit_dispatch(live, requests, cfg)
            sim = simulate(replace(cfg, multi_prefill=args.multi_prefill),
                           traffic, batching, live["seed"], requests, model)
            save(out/path.name, sim)
            by_id = {j["request_id"]:j for j in sim["jobs"]}
            samples = compare_steps(live,model)
            write(out/(path.stem+"-steps.csv"),samples)
            pairs = []
            for real in live["jobs"]:
                pred = by_id[real["request_id"]]
                shared = ("request_id","arrival","input_tokens","output_tokens","generated")
                assert all(real[f]==pred[f] for f in shared)
                pairs.append({**{k:real[k] for k in shared}, **{
                    prefix+"_"+f:j[f] for prefix,j in (("real",real),("sim",pred))
                    for f in ("service","bucket","engine","admitted","reused","ttft_ms","tpot_ms","finish")}})
            write(out/(path.stem+"-jobs.csv"),pairs)
            for group in [("service",),("service","bucket"),("service","engine"),("reused",)]:
                checks[group[-1]+"_matched"] = sum(all(x["real_"+g]==x["sim_"+g] for g in group) for x in pairs)
            if all(j["bucket"] is None for j in live["jobs"]):
                checks["bucket_matched"] = None
            checks["queued"] = sum(j["admitted"]>j["arrival"] for j in live["jobs"])
            checks["nonzero_service_samples"] = sum(any(map(any,v["service_prefills"]))
                                                      for v in live["decisions"].values())
            checks["nonzero_engine_loads"] = sum(any(x["running"] for x in v["engine_loads"])
                                                  for v in live["decisions"].values())
            checks["max_lateness_ms"] = max(arrivals[r.request_id]-r.arrival_ms for r in source)
            checks["policy_queues"] = sum(any(map(any,v["service_queues"])) for v in live["decisions"].values())
            steps = {}
            for mode in sorted(set(s["kind"] for s in samples)):
                rows = [s for s in samples if s["kind"] == mode]
                v = sorted(s["ape"] for s in rows if s["ape"] is not None)
                steps[mode] = dict(n=len(rows), median_ape=median(v) if v else None,
                                   p90_ape=v[ceil(.9*len(v))-1] if v else None)
            a,b = live["metrics"],sim["metrics"]
            report[path.stem] = dict(checks=checks,live=a,sim=b,steps=steps,
                delta_pct={f:100*(b[f]/a[f]-1) for f in a if a[f]})
            print(path.stem, checks, steps)
    if not report:
        raise ValueError("No completed trials")
    save(out/"summary.json", report)


if __name__ == "__main__":
    main()

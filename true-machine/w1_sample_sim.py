"""Complete the archived A100 W1 keep.npy sample 0 matrix with CPU workers.

Use the same A100_JOB/env.sh as single-window-20261229/kv1/kv80.py.
python -B -u w1_sample_sim.py w1 --work "$A100_JOB/NEW_DIR" --gpu-kv-tokens 322816 --workers 32
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import gc
import gzip
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
from time import monotonic
from unittest.mock import patch

PRIORITY = ("Cache-Cache", "Weighted-Fixed", "Balanced-Cache", "Pure-Cache",
            "User-Cache", "Weighted-Cache", "Cache-Fixed", "Length-Cache",
            "Cache-Dynamic", "Cache-Sticky", "Length-Dynamic", "Cache-Batch",
            "Cache-Isolated")


def load_sample(kv, reference):
    import anonymous
    import numpy as np
    from simulator import page_pool, simulation
    from simulator.policies.engine import tps

    loaded, manifest = anonymous.load_inputs("w1", kv.HERE)
    mask_file = kv.HERE / "keep.npy"
    if kv.digest(manifest) != reference["inputs_sha256"] or kv.sha(mask_file) != reference["masks_sha256"]:
        raise ValueError("W1 inputs or sample masks differ from the archived kv80 run")
    [(all_rows, m, _)] = loaded
    masks = np.load(mask_file, allow_pickle=False)
    if len(all_rows) != 6057 or masks.shape != (10,6057):
        raise ValueError("Unexpected W1 mask dimensions")
    # Preserve original request IDs, draws and page indices. No arrival scaling.
    anonymous.DRAWS = anonymous.draw_map(loaded)
    simulation.uniform = tps.uniform = anonymous.uniform
    kept = [q for q,keep in zip(all_rows,masks[0]) if keep]
    scored = [q for q in kept if q.arrival_ms >= m["start_ms"] + 120000]
    meta = dict(start_ms=m["start_ms"], end_ms=m["end_ms"], requests=len(kept),
                scored_requests=len(scored), scored_input_tokens=sum(q.input_tokens for q in scored),
                output_tokens=sum(q.output_tokens for q in kept), input_tokens=sum(q.input_tokens for q in kept))
    if meta != reference["windows"][0] or meta["end_ms"]-meta["start_ms"] != 1200000:
        raise ValueError("Unexpected sample 0 cohort")
    kv.warm, kv.inputs = 120000, [[(kept,meta)]]
    page_pool.build()
    return meta


def setup(kv, args, reference):
    # Same snapshot boundary as kv80.py. d.setup verifies the archived helpers
    # before replacing the old simulator with the multi-prefill version.
    kv.d.setup(args)
    for name in list(sys.modules):
        if name.split(".")[0] in ("simulator", "w1", "w2", "tools", "anonymous", "sweep"):
            del sys.modules[name]
    sys.path.insert(0,str(kv.repo))
    from simulator import constants as hw
    from simulator.simulation import Config
    from simulator.policies.base import PolicyConfig
    from w1 import run
    import anonymous, sweep

    if (not all(Path(x.__file__).resolve().is_relative_to(kv.repo) for x in (run,hw))
            or hw.HBM_PAGES * hw.PAGE != 322816 or args.gpu_kv_tokens != 322816):
        raise RuntimeError("Expected the archived A100 simulator and 322816 GPU KV tokens")
    fields = dict(reference["config"])
    kv.run1 = run
    kv.cfg = Config(policy=PolicyConfig(**fields.pop("policy")), **fields)
    if (not kv.cfg.multi_prefill or kv.cfg.token_limit != 322816 or
            kv.cfg.cache_tokens != hw.CACHE_TOKENS or kv.digest(asdict(kv.cfg)) != kv.digest(reference["config"])):
        raise RuntimeError("Unexpected W1 configuration")
    return load_sample(kv,reference)


def fit(kv, args, reference):
    import fast_routed
    from fast_multi import validate
    from simulator.frontier.native import NativeTiming

    # Reuse the exact fitted 94-layer model for the multi-prompt path.
    with patch.object(fast_routed, "make_predict", wraps=fast_routed.make_predict) as capture:
        scalar, info = kv.d.fit(args)
    if info != reference["timing"]:
        raise RuntimeError("Timing calibration differs from kv80.py")
    pred = capture.call_args.args[0]
    timing = NativeTiming.from_frontier(pred,gpu="A100",predict=scalar.predict)
    multi, checks = validate(pred)
    kv.d.save(args.work/"multi_checks.json",checks)
    if checks["shapes"] != 48 or checks["layers"] != 94 or checks["max_abs_ms"] >= 1e-9:
        raise RuntimeError("Multi-prefill check failed")
    kv.engine = replace(timing,predict_batch=multi)


def matrix():
    from simulator.matrix import SEEDS
    from simulator.policies.service import LABELS as routes
    from simulator.policies.engine import LABELS as engines
    pairs = {f"{r}-{e}":(t,b) for t,r in routes.items() for b,e in engines.items()
             if r != "HRW" and e not in ("Multi","PD","Stage")}
    labels = [*PRIORITY, *sorted(pairs.keys()-set(PRIORITY))]
    keys = [(0,*pairs[label],seed) for seed in SEEDS for label in labels]
    if len(keys) != len(set(keys)) or len(keys) != 560 or SEEDS[0] != 7:
        raise ValueError("Expected 56 distinct comparable pairs and ten seeds")
    return keys


def metrics(row):
    [win] = row["windows"]
    c, audit = win["counts"], win["kv_audit"]
    m = dict(row["metrics"], ttft_pass_pct=100*c["ttft_pass"]/c["requests"],
             tpot_pass_pct=100*c["tpot_pass"]/c["tpot_samples"], drain_mean_ms=win["drain_ms"])
    return dict(sample=0, traffic=row["traffic"], batching=row["batching"], seed=row["seed"],
                metrics=m, peak_pinned_tokens=audit["peak_pinned_tokens"],
                windows_above_gpu=int(audit["peak_pinned_tokens"] > 322816))


def main():
    start = monotonic()
    base = Path(os.environ["A100_JOB"]).resolve() / "single-window-20261229/kv1"
    sys.path.insert(0,str(base))
    if sys.argv[1:2] != ["w1"]:
        raise SystemExit("Expected w1 followed by the original kv80.py flags")
    import kv80 as kv  # consumes the w1 argument
    args = kv.d.arguments()
    if args.strict or args.admission != "capped" or args.check_inputs:
        raise ValueError("Use the original capped scalar replay arguments")
    if any((args.work/name).exists() for name in ("checkpoint.jsonl","metrics.json")):
        raise FileExistsError("Choose a fresh --work directory")
    origin = base / "part0/result.json.gz"
    with gzip.open(origin) as f:
        reference = json.load(f)
    controls = {(0,r["traffic"],r["batching"],r["seed"]):r
                for r in reference["runs"] if r["sample"] == 0}
    meta = setup(kv,args,reference)
    keys = matrix()
    if len(controls) != 20 or not controls.keys() <= set(keys):
        raise ValueError("Expected 20 archived controls for sample 0")
    print("W1 sample 0",meta,flush=True)
    fit(kv,args,reference)
    doc = dict(workload="W1", gpu="A100", mode="e3", sample=0, services=3, engines_per_service=4,
               gpu_kv_tokens=322816, rate=1.0, retained=.8, window_count=1, warmup_ms=120000,
               window_ms=1200000, requests=meta["requests"], scored=meta["scored_requests"],
               multi_prefill=True, config=reference["config"], windows=[meta],
               masks_sha256=reference["masks_sha256"], inputs_sha256=reference["inputs_sha256"],
               control_sha256=kv.sha(origin), frontier_commit=reference["timing"]["frontier_commit"],
               seeds=list(dict.fromkeys(k[3] for k in keys)), traffic=list(dict.fromkeys(k[1] for k in keys)),
               batching=list(dict.fromkeys(k[2] for k in keys)), expected_runs=len(keys))
    gc.collect()
    gc.freeze()
    if len(os.listdir("/proc/self/task")) != 1:
        raise RuntimeError("Expected a single-threaded parent before forking")
    rows = {}
    verified = 0
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("fork"),
                             initializer=kv.init) as pool, (args.work/"checkpoint.jsonl").open("x") as log:
        tasks = {pool.submit(kv.worker,k):k for k in keys}
        for future in as_completed(tasks):
            k = tasks[future]
            row = future.result()
            if k in controls:
                if row != controls[k]:
                    raise RuntimeError(f"Replay differs from archived control {k}")
                verified += 1
            print(json.dumps(row,allow_nan=False),file=log,flush=True)
            rows[k] = metrics(row)
            n = len(rows)
            if k[3] == 7 or n % 20 == 0:
                doc.update(runs=[rows[key] for key in keys if key in rows],
                           controls_matched=verified, complete=n == len(keys))
                kv.d.save(args.work/"metrics.json",doc)
                print("W1",n,"/",len(keys),"controls",verified,"/ 20",
                      round(monotonic()-start,1),"s",flush=True)
    print("Complete",args.work/"metrics.json",flush=True)


if __name__ == "__main__":
    main()

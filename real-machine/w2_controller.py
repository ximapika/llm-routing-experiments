"""Single-window W2 P-pool replay on six services with two A100 TP8 engines each."""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, replace
import ipaddress
import json
import os
from pathlib import Path

# Set A100 capacity before importing any policy or trace module.
import w1_controller as controller
from metrics.report import comparable
from simulator.constants import HBM_PAGES, KV_BYTES, PAGE
from simulator.matrix import PREFILL_ENGINES, ROUTES
from simulator.policies import engine, service
import w2_input as inputs


REFERENCE = (controller.ROOT / "results/a100/single-window/w2-15min-512"
             / f"sample{inputs.SAMPLE}-seed{inputs.SEED}.csv")
# Cover all three length-band leaders and the Dynamic control pair first.
# Interleave the rest of the slow and fast cases to avoid a long tail at the end.
FIRST = ("Length-Dynamic", "Cache-Dynamic", "Weighted-Dynamic",
         "Length-Fixed", "Cache-Batch", "BinPack-Isolated",
         "Length-Length", "Cache-Length", "Weighted-Isolated",
         "Cache-Cache", "Length-Cache", "Weighted-Fixed")
LENGTH26 = dict(long_min=26624, split=36864, short_max=49152, weight=5.0,
                long_services=[1, 2, 3, 4, 5])


def order():
    with REFERENCE.open(encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["comparable"] == "True"]
    expected = {service.LABELS[t]+"-"+engine.LABELS[b] for t in ROUTES for b in PREFILL_ENGINES
                if comparable("W2", (service.LABELS[t], engine.LABELS[b]))}
    pairs = {r["routing"]+"-"+r["engine"]: float(r["ttft_p90_ms"]) for r in rows}
    if (len(rows) != 36 or len(pairs) != 36 or set(pairs) != expected
            or len(set(FIRST)) != len(FIRST) or not set(FIRST) <= expected
            or any(int(r["sample"]) != inputs.SAMPLE or int(r["seed"]) != inputs.SEED for r in rows)):
        raise ValueError("Unexpected W2 sample, seed or comparable policies")
    rest = sorted(expected-set(FIRST), key=lambda k:(pairs[k], k))
    labels = list(FIRST)
    while rest:
        labels.append(rest.pop(0))
        if rest:
            labels.append(rest.pop())
    return labels


def matrix26_replays(labels):
    """Preserve the pilot and unmodified pairs' cache namespaces across restarts."""
    from w2_policy import Router, Length263648Router
    baseline = controller.Replay("w2", inputs, Router, inputs.SEED)
    revised = controller.Replay("w2", inputs, Length263648Router, inputs.SEED, LENGTH26)
    length = [p for p in labels if p.startswith("Length-")]
    return {p: (36 + length.index(p), revised) if p in length else (i, baseline)
            for i, p in enumerate(labels)}


def prepare(data, *, matrix26=False):
    host_pages = (controller.HOST_GIB * 2**30) // (PAGE * KV_BYTES)
    cfg = replace(controller.config(6, 2), token_limit=322816, multi_prefill=True,
                  cache_tokens=(HBM_PAGES+host_pages)*PAGE)
    if HBM_PAGES * PAGE != cfg.token_limit or cfg.cache_tokens != 1750656:
        raise ValueError("Expected A100 and 512 GiB host KV per engine")
    info, package = inputs.package_info(data)
    rows = inputs.load_window(data, 0, inputs.SEED)
    if (len(rows) != inputs.COHORT[0] or any(r.output_tokens != 1 or r.input_tokens+1 > 163840
            for r in rows) or any(a.arrival_ms > b.arrival_ms for a, b in zip(rows, rows[1:]))):
        raise ValueError("Expected one output token and monotone W2 arrivals")
    plan = dict(workload="w2", order=order(), config=asdict(cfg), seed=inputs.SEED,
                package=package, host_gib=controller.HOST_GIB, offset_ms=inputs.OFFSET_MS,
                rate=1.0, sample_denominator=41, output_tokens=1, prefill_only=True,
                source_windows=info["profiles"][inputs.SAMPLE]["windows"],
                warmup_ms=inputs.WARMUP_MS, end_ms=inputs.WINDOW_MS,
                mask=inputs.MASK_SHA256, sample=inputs.SAMPLE, cohort=inputs.COHORT)
    if matrix26:
        replays = matrix26_replays(plan["order"])
        plan.update(length_routing=LENGTH26, results_dir="results26",
                    epochs={p: e for p, (e, _) in replays.items()})
    return plan, cfg, rows


def priority_trials(job, cfg, rows, channels, package):
    """Read optional Length-only requests between fully drained windows."""
    from w2_policy import Length263648Router
    base = job.parent.parent
    control = base/"length26.json"
    if not control.exists():
        return
    labels = json.loads(control.read_bytes())
    allowed = [p for p in order() if p.startswith("Length-")]
    if not isinstance(labels, list) or not set(labels) <= set(allowed):
        raise ValueError("Unexpected W2 priority trial")
    root = base/"length26"
    root.mkdir(exist_ok=True)
    replay = controller.Replay("w2", inputs, Length263648Router, inputs.SEED, LENGTH26)
    for label in labels:
        folder = root/label
        if (folder/"w0.json").exists() or (folder/"w0.started").exists():
            continue
        while (job/"pause").exists():
            controller.sleep(3)
        if (job/"finish").exists():
            return
        print("priority Length 26/36/48", label, flush=True)
        controller.trial(folder, 0, 36+allowed.index(label), cfg, rows, channels,
                         package, replay=replay)


def main():
    from w2_policy import Router
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("--matrix26", action="store_true",
                        help="Run the 36-pair W2 matrix with 26K/36K/48K Length traffic routing")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--host")
    group.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    if args.host and not ipaddress.IPv4Address(args.host).is_private:
        parser.error("Use an internal address")
    plan, cfg, rows = prepare(os.environ["W2_DATA"], matrix26=args.matrix26)
    controller.save(args.job/"plan.json", plan)
    if not args.plan_only:
        if args.matrix26:
            controller.serve(args.job, args.host, [rows], cfg, plan["package"],
                             labels=plan["order"], results_dir=plan["results_dir"],
                             replay_by_label=matrix26_replays(plan["order"]))
            return
        replay = controller.Replay("w2", inputs, Router, inputs.SEED)
        controller.serve(args.job, args.host, [rows], cfg, plan["package"],
                         replay=replay, labels=plan["order"], before_window=priority_trials)


if __name__ == "__main__":
    os.umask(0o077)
    main()

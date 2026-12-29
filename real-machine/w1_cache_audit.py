"""Audit cold starts without reading any raw text or touching running engines."""
from __future__ import annotations

import argparse
from bisect import bisect_left, insort
from collections import defaultdict
import csv
from itertools import groupby
import json
from pathlib import Path
import sys
from time import sleep

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from w1_input import MASK_SHA256, PAGE, SAMPLE, load_window, package_info

LANES = {f"{s}-{e}" for s in range(3) for e in range(4)}
ZERO_ON_RESET = ("running", "tokens", "prefills", "prefill_tokens", "waiting", "gpu_kv_usage")
COUNTS = ("requests", "engines", "first_hits", "hit_requests", "host_requests", "unexplained")


def check(jobs, paths):
    """Require a same-engine, same-window source for every reported prefix.

    Admission bounds the possible sources. For a tie, try smaller hits first.
    A source claiming a longer match would itself need a source for the shorter
    prefix. Only a cold request or a grounded hit may establish a new source
    within that batch. Two identical claims cannot justify each other.
    """
    previous = defaultdict(list)
    hits = host = first_hits = 0
    unexplained = []

    def key(j):
        return j["admitted"], j["service"], j["engine"]

    for (_, service, engine), group in groupby(sorted(jobs, key=key), key=key):
        candidates = previous[service, engine]
        group = sorted(group, key=lambda j: j["reused"])
        if not candidates and all(j["reused"] or j["external"] for j in group):
            first_hits += 1
        deferred = []
        for j in group:
            n, ext = j["reused"], j["external"]
            hits += n > 0
            host += ext > 0
            rid = j["request_id"]
            path = paths[rid]
            valid = (type(n) is int and type(ext) is int and 0 <= ext <= n
                     and n % PAGE == 0 and ext % PAGE == 0 and n*4 <= len(path)*PAGE
                     and ("input_tokens" not in j or n < j["input_tokens"])
                     and (not ext or n % 256 == 0))
            if valid and n:
                prefix = path[:4*(n//PAGE)]
                pos = bisect_left(candidates, prefix)
                valid = pos < len(candidates) and candidates[pos].startswith(prefix)
            if valid:
                insort(candidates, path)
            else:
                unexplained.append(rid)
                deferred.append(path)
        # A suspect request can still compute its prompt for later arrivals.
        for path in deferred:
            insort(candidates, path)
    return dict(requests=len(jobs), engines=len(previous), first_hits=first_hits,
                hit_requests=hits, host_requests=host, unexplained=len(unexplained),
                examples=" ".join(map(str, unexplained[:8])))


def reset_check(result, run):
    """Count distinct TP8 lanes reporting the expected drained reset."""
    resets = result.get("resets", {})
    if not isinstance(resets, dict):
        return 0, False
    expected = dict(kind="reset", run=run, epoch=result["epoch"], window=result["window"])
    ok = sum(isinstance(r, dict)
             and all(r.get(k) == v for k, v in expected.items())
             and all(r.get(k) == 0 for k in ZERO_ON_RESET)
             for lane, r in resets.items() if lane in LANES)
    return ok, ok == len(LANES) and resets.keys() == LANES


def audit_row(path, windows, epochs, package):
    """Keep a visible warning row even for an incomplete or malformed result."""
    row = dict(policy=path.parent.name, window=int(path.stem[1:]), epoch=-1,
               **dict.fromkeys(COUNTS, 0), examples="", reset_count=0, warning="")
    warnings = []
    try:
        result = json.loads(path.read_text())
        epoch, i = result["epoch"], result["window"]
        if type(epoch) is not int or not 0 <= epoch < 512:
            warnings.append("invalid_epoch")
        else:
            row["epoch"] = epoch
            if epoch in epochs:
                warnings.append("repeated_epoch")
            epochs.add(epoch)
        if result.get("package") != package:
            warnings.append("package")
        if result.get("mask") != MASK_SHA256:
            warnings.append("mask")
        if type(result.get("sample")) is not int or result["sample"] != SAMPLE:
            warnings.append("sample")
        row["reset_count"], ok = reset_check(result, f"{row['policy']}/{path.stem}")
        if not ok:
            warnings.append("resets")
        jobs = result["jobs"]
        row["requests"] = len(jobs)
        if type(i) is not int or i != 0 or i != row["window"]:
            warnings.append("window")
        elif len(jobs) != len(windows[i]) or {j["request_id"] for j in jobs} != windows[i].keys():
            warnings.append("cohort")
        else:
            if any(f"{j['service']}-{j['engine']}" not in LANES for j in jobs):
                warnings.append("lane")
            row.update(check(jobs, windows[i]))
            warnings.extend(k for k in ("first_hits", "unexplained") if row[k])
    except (KeyError, IndexError, TypeError, ValueError, OverflowError, OSError) as exc:
        warnings.append(f"malformed:{type(exc).__name__}")
    row["warning"] = " ".join(warnings)
    if warnings:
        print("WARNING", path, row["warning"], file=sys.stderr, flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--watch-job", type=Path)
    args = parser.parse_args()
    info, package = package_info(args.data)
    windows = [{r.request_id:r.pages.tobytes() for r in load_window(args.data, i)}
               for i in range(len(info["profiles"][0]["windows"]))]
    done, rows, epochs = set(), [], set()
    while True:
        stopped = not args.watch_job or (args.watch_job/"stop").exists()
        paths = set(args.results.glob("*/w[01].json")) - done
        if paths:
            publish(args.results, sorted(paths), windows, rows, epochs, package)
            done.update(paths)
        if stopped:
            return
        sleep(10)


def publish(directory, paths, windows, rows, epochs, package):
    for path in paths:
        rows.append(audit_row(path, windows, epochs, package))
    if not rows:
        return
    target = directory/"cache_audit.csv"
    with target.with_suffix(".csv.tmp").open("w", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(sorted(rows,key=lambda r:r["epoch"]))
    target.with_suffix(".csv.tmp").replace(target)
    print(len(rows), "windows", {k:sum(row[k] for row in rows) for k in COUNTS},
          "warnings", sum(bool(row["warning"]) for row in rows), flush=True)


if __name__ == "__main__":
    main()

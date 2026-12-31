"""Check W2 cold resets, the input cohort and same-trial sources of KV reuse."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from time import sleep

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from w1_cache_audit import COUNTS, ZERO_ON_RESET, check
from w2_input import MASK_SHA256, PACKAGE_SHA256, SAMPLE, SEED, load_window

LANES = {f"{s}-{e}" for s in range(6) for e in range(2)}


def audit_row(path, paths, cohort, epochs):
    """Report a warning for a bad record without stopping subsequent audits."""
    row = dict(policy=path.parent.name, window=0, epoch=-1, **dict.fromkeys(COUNTS, 0),
               examples="", reset_count=0, warning="")
    warnings = []
    try:
        result = json.loads(path.read_text())
        epoch = result["epoch"]
        if type(epoch) is not int or not 0 <= epoch < 512:
            warnings.append("invalid_epoch")
        else:
            row["epoch"] = epoch
            if epoch in epochs:
                warnings.append("repeated_epoch")
            epochs.add(epoch)
        expected = dict(workload="w2", window=0, package=PACKAGE_SHA256,
                        mask=MASK_SHA256, sample=SAMPLE, seed=SEED)
        warnings.extend(k for k, v in expected.items() if result.get(k) != v)
        resets = result.get("resets", {})
        tag = dict(kind="reset", run=f"{row['policy']}/w0", epoch=epoch, window=0)
        if isinstance(resets, dict):
            row["reset_count"] = sum(
                lane in LANES and isinstance(r, dict)
                and all(r.get(k) == v for k, v in tag.items())
                and all(r.get(k) == 0 for k in ZERO_ON_RESET)
                for lane, r in resets.items())
        if row["reset_count"] != len(LANES) or len(resets) != len(LANES):
            warnings.append("resets")
        jobs = result["jobs"]
        row["requests"] = len(jobs)
        if (len(jobs) != len(cohort) or
                {j["request_id"]: (j["planned_ms"], j["input_tokens"]) for j in jobs} != cohort):
            warnings.append("cohort")
        else:
            if any(f"{j['service']}-{j['engine']}" not in LANES for j in jobs):
                warnings.append("lane")
            if any(j["output_tokens"] != 1 or j["generated"] != 1 for j in jobs):
                warnings.append("outputs")
            # vLLM reports real GPU hits at 16-token granularity even though
            # the trace and LMCache only specify whole 256-token blocks.
            row.update(check(jobs, paths))
            warnings.extend(k for k in ("first_hits", "unexplained") if row[k])
    except (KeyError, IndexError, TypeError, ValueError, OSError) as exc:
        warnings.append(f"malformed:{type(exc).__name__}")
    row["warning"] = " ".join(warnings)
    if warnings:
        print("WARNING", path, row["warning"], file=sys.stderr, flush=True)
    return row


def audit(data, results, watch_job=None):
    requests = load_window(data)
    paths = {r.request_id: r.pages.tobytes() for r in requests}
    cohort = {r.request_id: (r.arrival_ms, r.input_tokens) for r in requests}
    done, rows, epochs = set(), [], set()
    while True:
        stopped = not watch_job or (watch_job / "stop").exists()
        new = set(results.glob("*/w0.json")) - done
        if new:
            rows.extend(audit_row(path, paths, cohort, epochs) for path in sorted(new))
            done.update(new)
            target = results / "cache_audit.csv"
            tmp = target.with_suffix(".csv.tmp")
            with tmp.open("w", newline="") as stream:
                out = csv.DictWriter(stream, fieldnames=list(rows[0]))
                out.writeheader()
                out.writerows(sorted(rows, key=lambda r: r["epoch"]))
            tmp.replace(target)
            print(len(rows), "windows", {k: sum(row[k] for row in rows) for k in COUNTS},
                  "warnings", sum(bool(row["warning"]) for row in rows), flush=True)
        if stopped:
            return
        sleep(10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--watch-job", type=Path)
    args = parser.parse_args()
    audit(args.data, args.results, args.watch_job)

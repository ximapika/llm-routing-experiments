"""Publish aggregate-only E0–E3 results and compare the same policy and seed across modes."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import mean

from simulator.modes import DIAGNOSTICS, MODES
from simulator.policies.engine import BUCKETED
from .plot import coordinates, draw, pareto
from .report import BAND_FIELDS, BANDS, ENGINES, METRICS, ROUTES, ranking, read_results, write_report


def subset(data, keys):
    return {k: data[k] for k in keys}


def rates(total):
    """Pool counts over scored requests only. An absent denominator is not a zero error."""
    def pct(key, denominator):
        return 100 * total[key] / total[denominator] if total[denominator] else None

    row = dict(scored=total["load_n"], load_mae_pp=pct("load_ae", "load_n"),
               different_engine_pct=pct("steals", "load_n"))
    for layer in ("service", "engine"):
        row[layer + "_mae_pp"] = pct(layer + "_hit_ae", layer + "_n")
        row[layer + "_predicted_pct"] = pct(layer + "_predicted", layer + "_n")
        row[layer + "_false_pct"] = pct(layer + "_false", layer + "_predicted")
    return row


def aggregate(data):
    # Keep the public metrics schema. Never copy paths, request identifiers,
    # per-window metadata or raw run objects into the release directory.
    public = subset(data, ("workload", "frontier_commit", "seeds", "traffic", "batching"))
    public["runs"] = []
    totals = defaultdict(Counter)
    fields = [f for keys in METRICS[data["workload"]].values() for f in keys]
    policy = data["config"]["policy"]
    for run in data["runs"]:
        row = subset(run, ("traffic", "batching", "seed"))
        row["metrics"] = subset(run["metrics"], fields)
        if data["workload"] == "W2":
            row["by_input"] = {k: subset(run["by_input"][k], BAND_FIELDS) for k in BANDS}
        public["runs"].append(row)
        pair = ROUTES[run["traffic"]], ENGINES[run["batching"]]
        for window in run["windows"]:
            d = subset(window["diagnostics"], DIAGNOSTICS)
            n = window["counts"]["requests"]
            if d["load_n"] != n or not 0 <= window["steals"] <= n:
                raise ValueError("Incorrect number of scored arrivals")
            for layer, active in (("service", pair[0] in ("Cache", "Pure", "Balanced", "Length")),
                                  ("engine", pair[1] in ("Cache", "Multi"))):
                count = d[layer + "_n"]
                err = d[layer + "_hit_ae"]
                if (count != (n if active else 0) or not 0 <= err <= count or
                        not 0 <= d[layer + "_false"] <= d[layer + "_predicted"] <= count or
                        (not policy["estimated"] and (err or d[layer + "_false"]))):
                    raise ValueError(f"Inconsistent {layer} observation counts for {pair}")
            if not 0 <= d["load_ae"] <= n or (not policy["reported"] and d["load_ae"]):
                raise ValueError(f"Inconsistent load errors for {pair}")
            totals[pair].update(d, steals=window["steals"])
    observations = {pair: rates(total) for pair, total in totals.items()}
    bucketed = {ENGINES[key] for key in BUCKETED}
    for pair, row in observations.items():
        if pair[1] not in bucketed:
            row["different_engine_pct"] = None
    return public, observations


def keyed(data):
    return {(ROUTES[r["traffic"]], ENGINES[r["batching"]], r["seed"]): r for r in data["runs"]}


def check_modes(data, mode, previous):
    policy = data["config"]["policy"].copy()
    if (data["mode"] != mode or not policy["revised"] or
            policy.pop("estimated") != (mode in ("e1", "e3")) or
            policy.pop("reported") != (mode in ("e2", "e3"))):
        raise ValueError(f"Unexpected switches for {mode}")
    settings = {k: v for k, v in data.items() if k not in ("runs", "mode")}
    settings["config"] = dict(data["config"], policy=policy)
    if previous and settings != previous:
        raise ValueError("Replay inputs or policy parameters differ between modes")
    return settings


def write_table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def verify_legacy(path, settings, snapshot):
    """Check the private replay against the published fields without exporting any windows."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["mode"] != "legacy" or data["config"]["policy"]["revised"]:
        raise ValueError("Expected an original replay as the control")
    for key, value in settings.items():
        if key != "config" and data[key] != value:
            raise ValueError(f"Legacy and revised runs disagree on {key}")
    replay = keyed(data)
    if len(replay) != len(data["runs"]) or replay.keys() != snapshot.keys():
        raise ValueError("Missing or duplicate legacy trial")
    for key, expected in snapshot.items():
        trial = replay[key]
        if (subset(trial["metrics"], expected["metrics"]) != expected["metrics"] or
                trial.get("by_input") != expected.get("by_input")):
            raise ValueError(f"Legacy replay does not reproduce the published trial {key}")


def sensitivity(workload, source, scenarios, settings):
    """Keep the workload and policy settings fixed apart from timing and priority."""
    rows = []
    for name in ("e3", *scenarios):
        path = source / name / "results.json"
        sweep = read_results(path, workload)
        data = json.loads(path.read_text(encoding="utf-8"))
        config = data["config"]["policy"]
        expected = check_modes(data, "e3", None)
        for field in ("report_ms", "report_delay_ms", "service_order"):
            expected["config"]["policy"][field] = settings["config"]["policy"][field]
        if expected != settings:
            raise ValueError(f"Incompatible sensitivity run {name}")
        rank = ranking(sweep, sweep.pooled, "ttft_p90_ms")
        for pair in rank:
            row = dict(report_ms=config["report_ms"], report_delay_ms=config["report_delay_ms"],
                       service_order=json.dumps(config["service_order"]), routing=pair[0], engine=pair[1],
                       rank=rank[pair], **sweep.pooled[pair])
            row.update({k + "_p90_ms": cells[pair]["ttft_p90_ms"] for k, cells in sweep.bands.items()})
            rows.append(row)
    return rows


def compare(workload, source, baseline, output, extra=()):
    previous = None
    rows = []
    original = read_results(baseline, workload)
    legacy = keyed(json.loads(baseline.read_text(encoding="utf-8")))
    metric = "ttft_p90_ms"
    old_rank = ranking(original, original.pooled, metric)
    for mode in MODES:
        path = source / mode / "results.json"
        sweep = read_results(path, workload)
        data = json.loads(path.read_text(encoding="utf-8"))
        previous = check_modes(data, mode, previous)
        if sweep.seeds != original.seeds or sweep.timing != original.timing:
            raise ValueError("Different seeds or timing version from baseline")
        public, diagnostics = aggregate(data)
        if mode == "e0":
            e0 = sweep.pooled
            control = source / "legacy" / "results.json"
            if control.is_file():
                verify_legacy(control, previous, legacy)
        front = pareto(coordinates(sweep))
        rank = ranking(sweep, sweep.pooled, metric)
        runs = keyed(public)
        for pair, m in sweep.pooled.items():
            diffs = [runs[pair + (seed,)]["metrics"][metric] - legacy[pair + (seed,)]["metrics"][metric]
                     for seed in sweep.seeds]
            row = dict(mode=mode, routing=pair[0], engine=pair[1], rank=rank.get(pair),
                       legacy_rank=old_rank.get(pair), pareto=pair in front if pair in rank else None,
                       **m, delta_legacy_ms=mean(diffs), delta_e0_ms=m[metric] - e0[pair][metric],
                       faster_than_legacy=sum(v < 0 for v in diffs),
                       equal_to_legacy=sum(v == 0 for v in diffs), **diagnostics[pair])
            if sweep.bands:
                row.update({band + "_p90_ms": cells[pair][metric] for band, cells in sweep.bands.items()})
            rows.append(row)
        directory = output / mode
        write_report(sweep, directory)
        (directory / "metrics.json").write_text(json.dumps(public, separators=(",", ":"), allow_nan=False)
                                                 + "\n", encoding="utf-8")
        if mode == "e3":
            draw(sweep, directory)
    write_table(output / "comparison.csv", rows)
    if extra:
        write_table(output / "sensitivity.csv", sensitivity(workload, source, extra, previous))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload", choices=("w1", "w2"))
    parser.add_argument("--source", type=Path, default=Path("artifacts/revision"))
    parser.add_argument("--baseline", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/aggregate"))
    parser.add_argument("--extra", nargs="+", help="Additional E3 subdirectories for sensitivity analysis")
    args = parser.parse_args()
    w = args.workload
    compare(w.upper(), args.source / w, args.baseline / w / "metrics.json", args.output / w, args.extra)


if __name__ == "__main__":
    main()

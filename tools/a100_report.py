"""Publish the historical A100 snapshots or rebuild reports from public aggregates."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from metrics.report import (BAND_FIELDS, BANDS, ENGINES, METRICS, ROUTES, average, comparable,
                            matrix, read_results, write_csv)
from simulator.matrix import SEEDS

RESULTS = Path(__file__).resolve().parents[1] / "results/a100"
# Pin the two original server archives. A new run must not silently replace a
# published data set while keeping its hand-written interpretation.
ARCHIVES = {
    "W1": ("w1-80", "823881bdf53038f7e67f94f1a141d51ab12dcb3fb8222f5d86d6ca9f9bbba209"),
    "W2": ("w2-41", "a0b7eb3ff341b72e22933a5902910eb19c4fc1bea382c18d7a2051820ea38807"),
}
EXTRAS = {
    "W1": ("queue_p90_ms", "prefill_p90_ms", "ttft_pass_pct", "tpot_pass_pct",
           "prefix_hit_pct", "engine_busy_pct", "drain_mean_ms"),
    "W2": ("drain_mean_ms",),
}
MARK = "<!-- a100_report: generated matrices -->"
CAPACITY = 322816


def require(ok, message):
    if not ok:
        raise ValueError(message)


def import_archive(source, workload, output):
    name, sha = ARCHIVES[workload]
    path = source / "raw" / (name + ".json.gz")
    require(hashlib.sha256(path.read_bytes()).hexdigest() == sha, f"Unexpected archive: {path}")
    with gzip.open(path) as file:
        doc = json.load(file)
    timing = doc["timing"]
    w1 = workload == "W1"
    require(doc["gpu"] == "A100" and doc["mode"] == "e3" and doc["variant"] == "frontier-native"
            and timing["gpu_kv_tokens"] == CAPACITY and timing["interpolation"] is False
            and doc["rate"] == (0.8 if w1 else 1) and doc["denominator"] == (None if w1 else 41)
            and doc["seeds"] == list(SEEDS), f"Unexpected settings for {name}")
    seeds = list(SEEDS) if w1 else [f"{s}/{n}" for s in range(10) for n in SEEDS]
    result = dict(workload=workload, frontier_commit=timing["frontier_commit"],
                  traffic=list(ROUTES), batching=[k for k, v in ENGINES.items() if w1 or v != "Stage"],
                  seeds=seeds, runs=[], mode="e3", gpu="A100", gpu_kv_tokens=CAPACITY,
                  services=len(doc["config"]["policy"]["weights"]),
                  engines_per_service=doc["config"]["engines_per_service"],
                  rate=doc["rate"], sample_denominator=doc["denominator"],
                  window_ms=doc["window_ms"], warmup_ms=doc["warmup_ms"], archive_sha256=sha)
    fields = [k for group in METRICS[workload].values() for k in group] + list(EXTRAS[workload])
    # Whitelist aggregate metrics. Never publish the input package, paths, IDs,
    # clock traces or per-window request metadata.
    for row in doc["runs"]:
        windows = row["windows"]
        require(len(windows) == 2, "Incomplete run")
        peaks = [w["kv_audit"]["peak_pinned_tokens"] for w in windows]
        m = dict(row["metrics"], drain_mean_ms=mean(w["drain_ms"] for w in windows))
        if w1:
            def total(k):
                return sum(w["counts"][k] for w in windows)

            m["ttft_pass_pct"] = 100 * total("ttft_pass") / total("requests")
            m["tpot_pass_pct"] = 100 * total("tpot_pass") / total("tpot_samples")
        seed = row["seed"] if w1 else f"{row['sample']}/{row['seed']}"
        item = dict(seed=seed, traffic=row["traffic"], batching=row["batching"],
                    metrics={k: m[k] for k in fields}, peak_pinned_tokens=max(peaks),
                    windows_above_gpu=sum(x > CAPACITY for x in peaks))
        if not w1:
            item["by_input"] = {b: {k: row["by_input"][b][k] for k in BAND_FIELDS} for b in BANDS}
        result["runs"].append(item)
    if not w1:
        with (source / "sampling/samples-d41.csv").open() as f:
            samples = list(csv.DictReader(f))
        require(len(samples) == 10 and all(int(r["denominator"]) == 41 and int(r["seed"]) == s
                and int(r["scored"]) == sum(w["scored"] for w in doc["profiles"][s]["windows"])
                for s, r in enumerate(samples)), "W2 sample counts changed")
        with (output / "sampling.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(samples[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(samples)
    (output / "metrics.json").write_text(json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n")


def capacity_table(sweep, key, label):
    # A small footprint may be caused by a backed-up queue. Don't rank it.
    lines = [f"### {label}", "", "| Routing / Engine | " + " | ".join(sweep.engines) + " |",
             "|---|" + "---:|" * len(sweep.engines)]
    for route in ROUTES.values():
        cells = [f"{sweep.pooled[route, e][key]:,}" for e in sweep.engines]
        lines.append(f"| {route} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def rebuild(directory, workload):
    path = directory / "metrics.json"
    data = json.loads(path.read_text())
    require(data["archive_sha256"] == ARCHIVES[workload][1] and data["gpu_kv_tokens"] == CAPACITY,
            "Unexpected experiment")
    write_tables(directory, workload)


def _records(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _sample_tables(directory, data, trials, pooled):
    """Keep the 10 sampling seeds distinct from the 10 scheduler seeds."""
    samples = data["samples"]
    require(data["sample_fraction"] == .8 and data["rate"] == 1 and data["window_count"] == 1
            and data["multi_prefill"] and not data["interpolation"]
            and [s["sample"] for s in samples] == list(range(10))
            and data["seeds"] == [f"{i}/{seed}" for i in range(10) for seed in SEEDS],
            "Unexpected W1 sampling or pairing")
    by_sample = []
    for (route, engine), rows in trials.items():
        split = defaultdict(list)
        for row in rows:
            split[int(row["seed"].split("/")[0])].append(row)
        for sample, group in sorted(split.items()):
            by_sample.append(dict(sample=sample, routing=route, engine=engine,
                                  comparable=comparable("W1", (route, engine)), trials=len(group),
                                  **average([r["metrics"] for r in group], group[0]["metrics"]),
                                  peak_pinned_tokens=max(r["peak_pinned_tokens"] for r in group),
                                  windows_above_gpu=sum(r["windows_above_gpu"] for r in group)))
    _records(directory / "by_sample.csv", by_sample)
    _records(directory / "sampling.csv", samples)

    # The two workloads use different cohorts. Compare means and fractions, not raw counts.
    baseline_path = directory.parent / "w1" / "metrics.json"
    require(hashlib.sha256(baseline_path.read_bytes()).hexdigest() == data["scaled_metrics_sha256"],
            "Unexpected W1 rate-0.8 baseline")
    base = json.loads(baseline_path.read_bytes())
    require(base["rate"] == .8 and base["input_sha256"] == data["input_sha256"]
            and base["frontier_commit"] == data["frontier_commit"] and base["multi_prefill"],
            "Different baseline inputs or engine")
    old = read_results(baseline_path, "W1")
    over = defaultdict(int)
    for row in base["runs"]:
        over[ROUTES[row["traffic"]], ENGINES[row["batching"]]] += row["windows_above_gpu"]
    comparison = []
    for pair, values in pooled.items():
        ref = old.pooled[pair]
        record = dict(routing=pair[0], engine=pair[1], comparable=comparable("W1", pair))
        for key in ("ttft_p90_ms", "tpot_p90_ms", "kv_reuse_pct", "slo_pct"):
            record["scaled_" + key] = ref[key]
            record["sampled_" + key] = values[key]
            if key.endswith("_ms"):
                record[key[:-3] + "_change_pct"] = 100 * (values[key] / ref[key] - 1)
            else:
                record[key[:-4] + "_change_pp"] = values[key] - ref[key]
        record["scaled_over_gpu_pct"] = 100 * over[pair] / len(old.seeds)
        record["sampled_over_gpu_pct"] = 100 * values["seeds_above_gpu"] / len(data["seeds"])
        comparison.append(record)
    _records(directory / "vs_rate.csv", comparison)


def write_tables(directory, workload):
    """Render a validated aggregate snapshot without changing the historical archive pins."""
    path = directory / "metrics.json"
    sweep = read_results(path, workload)
    data = json.loads(path.read_text())
    require(sweep.window_count in (1, 2) and data["gpu_kv_tokens"] == CAPACITY,
            "Unexpected window count or capacity")
    trials = defaultdict(list)
    for row in data["runs"]:
        trials[ROUTES[row["traffic"]], ENGINES[row["batching"]]].append(row)
    for pair, values in sweep.pooled.items():
        rows = trials[pair]
        values.update(average([r["metrics"] for r in rows], EXTRAS[workload]))
        values.update(peak_pinned_tokens=max(r["peak_pinned_tokens"] for r in rows),
                      windows_above_gpu=sum(r["windows_above_gpu"] for r in rows),
                      seeds_above_gpu=sum(r["windows_above_gpu"] > 0 for r in rows))
        for band, cells in sweep.bands.items():
            values.update({f"{band}_{k}": v for k, v in cells[pair].items() if k != "n"})
    write_csv(directory / "summary.csv", sweep, {"pooled": sweep.pooled})
    if workload == "W1" and data.get("sample_fraction") is not None:
        _sample_tables(directory, data, trials, sweep.pooled)
    if sweep.bands:
        write_csv(directory / "by_length.csv", sweep, sweep.bands)

    with (directory / "matrices.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["metric", "routing", *sweep.engines])
        for key in next(iter(sweep.pooled.values())):
            for route in ROUTES.values():
                writer.writerow([key, route, *(sweep.pooled[route, e][key] for e in sweep.engines)])

    report = directory / "report.md"
    intro = report.read_text().split(MARK, 1)[0].rstrip()
    parts = [intro, MARK]
    names = {"Latency": "延迟", "Throughput": "吞吐与达标率", "Efficiency": "缓存与计算效率"}
    for group, fields in METRICS[workload].items():
        parts.append("## " + names[group])
        parts.extend(matrix(sweep, sweep.pooled, k) for k in fields)
    parts.append("## 补充指标")
    parts.extend(matrix(sweep, sweep.pooled, k) for k in EXTRAS[workload])
    for band, label in zip(BANDS, ("短请求", "中等请求", "长请求")):
        if band in sweep.bands:
            parts.append("## " + label)
            parts.extend(matrix(sweep, sweep.bands[band], k) for k in BAND_FIELDS if k != "n")
    parts.append("## GPU KV 容量检查")
    parts.append("以下三表覆盖全部组合。峰值包含活动和预留页，不含可驱逐的历史前缀。"
                 "容量为每引擎 322,816 tokens。" +
                 ("每次回放含两个窗口，超限一次即计入该次回放。" if sweep.window_count == 2
                  else "每次回放只有一个窗口，超限窗口数等于超限回放数。"))
    for key, label in (("peak_pinned_tokens", "单引擎峰值（tokens）"),
                       ("windows_above_gpu", f"超限窗口数（共 {sweep.window_count * len(sweep.seeds)} 个）"),
                       ("seeds_above_gpu", f"超限回放数（共 {len(sweep.seeds)} 次）")):
        parts.append(capacity_table(sweep, key, label))
    report.write_text("\n\n".join(parts) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Optional directory with original raw/ and sampling/ archives")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--single-window", action="store_true", help="Rebuild the continuous multi-prefill snapshot")
    group.add_argument("--w1-kv80", action="store_true", help="Rebuild W1 at 80% prefix sampling")
    args = parser.parse_args()
    if (args.single_window or args.w1_kv80) and args.source:
        parser.error("--source expects the historical double-window archives")
    if args.w1_kv80:
        folder = RESULTS / "single-window" / "w1-kv80"
        write_tables(folder, "W1")
        print(folder / "report.md")
        raise SystemExit(0)
    for workload in ARCHIVES:
        folder = RESULTS / workload.lower()
        if args.single_window:
            folder = RESULTS / "single-window" / workload.lower()
            write_tables(folder, workload)
            print(folder / "report.md")
            continue
        if args.source:
            import_archive(args.source, workload, folder)
        rebuild(folder, workload)
        print(folder / "report.md")

"""Validate a paired sweep, aggregate seed-level metrics and write ranked matrices."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from itertools import product
import json
import math
from pathlib import Path
from statistics import mean

ROUTES = {
    "weighted": "Weighted", "cache_aware": "Cache", "length_aware": "Length",
    "bin_pack": "BinPack", "cache_aware_pure": "Pure", "cache_aware_balanced": "Balanced",
    "user_weighted": "User", "session_affinity_hrw": "HRW",
}
ENGINES = {
    "fixed-continuous-batching": "Fixed", "dynamic-continuous-batching": "Dynamic",
    "cache-aware-batching": "Cache", "length-aware-batching": "Length",
    "batch-level": "Batch", "length-isolated-batching": "Isolated",
    "sticky-session-batching": "Sticky", "tps-batching": "TPS",
    "multi-stage-batching": "Multi", "pd-prefill-batching": "PD", "stage-batching": "Stage",
}
BANDS = ("short", "middle", "long")
BAND_FIELDS = ("n", "ttft_p90_ms", "queue_p90_ms", "prefill_p90_ms", "kv_reuse_pct", "ttft_pass_pct")
COMMON_LATENCY = ("ttft_p90_ms", "ttft_p50_ms", "ttft_p95_ms", "ttft_p99_ms")
EFFICIENCY = ("kv_reuse_pct", "gpu_util_pct", "mfu_pct")
METRICS = {
    "W1": {
        "Latency": COMMON_LATENCY + ("tpot_p90_ms", "tpot_p95_ms", "tpot_p99_ms", "e2e_p95_ms"),
        "Throughput": ("completed_rps", "output_tokens_s", "slo_pct"),
        "Efficiency": EFFICIENCY,
    },
    "W2": {
        "Latency": COMMON_LATENCY + ("queue_p90_ms", "prefill_p90_ms"),
        "Throughput": ("completed_rps", "input_tokens_s", "ttft_pass_pct"),
        "Efficiency": EFFICIENCY,
    },
}


def comparable(workload, pair):
    """Preserve the experiment's comparison set, including its fallback exclusions."""
    route, engine = pair
    if workload == "W1":
        return route != "HRW" and engine not in ("Multi", "PD", "Stage")
    return route not in ("User", "HRW") and engine not in ("Sticky", "TPS", "Multi", "PD")


def average(rows, fields):
    result = {}
    for key in fields:
        values = [row[key] for row in rows]
        if all(v is None for v in values):
            result[key] = None
        elif any(v is None or not math.isfinite(v) for v in values):
            raise ValueError(f"Inconsistent or non-finite metric: {key}")
        else:
            result[key] = mean(values)
    return result


@dataclass
class Sweep:
    workload: str
    seeds: list
    engines: list
    timing: str
    pooled: dict
    bands: dict

    @property
    def ranked(self):
        return [pair for pair in self.pooled if comparable(self.workload, pair)]


def read_results(path: Path, expected=None):
    data = json.loads(path.read_text(encoding="utf-8"))
    workload = data.get("workload")
    if workload not in METRICS or (expected and workload != expected):
        raise ValueError(f"Expected {expected or 'W1 or W2'} results, got {workload!r}")
    seeds = data["seeds"]
    engines = {k: v for k, v in ENGINES.items() if workload == "W1" or v != "Stage"}
    if set(data["traffic"]) != set(ROUTES) or set(data["batching"]) != set(engines):
        raise ValueError("Unexpected policy set")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Expected distinct scheduler seeds")
    index = {(r["traffic"], r["batching"], r["seed"]): r for r in data["runs"]}
    if len(index) != len(data["runs"]) or set(index) != set(product(ROUTES, engines, seeds)):
        raise ValueError("Missing or duplicated policy/seed combination")
    fields = [k for section in METRICS[workload].values() for k in section]
    pooled = {}
    bands = {band: {} for band in BANDS} if workload == "W2" else {}
    for t, b in product(ROUTES, engines):
        pair = ROUTES[t], engines[b]
        trials = [index[t, b, seed] for seed in seeds]
        # The runner already pools both windows before taking a quantile.
        pooled[pair] = average([row["metrics"] for row in trials], fields)
        for band in bands:
            bands[band][pair] = average([row["by_input"][band] for row in trials], BAND_FIELDS)
    return Sweep(workload, seeds, list(engines.values()), data["frontier_commit"], pooled, bands)


def ranking(sweep, cells, key):
    values = {p: cells[p][key] for p in sweep.ranked if cells[p][key] is not None}
    order = sorted(values, key=values.get, reverse=not key.endswith("_ms"))
    ranks = {}
    for i, pair in enumerate(order, 1):
        if i == 1 or not math.isclose(values[pair], previous, rel_tol=1e-12, abs_tol=1e-12):
            current, previous = i, values[pair]
        ranks[pair] = current
    return ranks


def matrix(sweep, cells, key):
    ranks = ranking(sweep, cells, key)
    arrow = "↓" if key.endswith("_ms") else "↑"
    title = key.replace("_ms", "_s") if key.startswith(("ttft_", "e2e_", "queue_", "prefill_")) else key
    scale = 1000 if title != key else 1

    def mark(value, eligible):
        return value if eligible else value + " †"

    def cell(pair):
        if cells[pair][key] is None:
            return "—"
        value = f"{cells[pair][key] / scale:,.4f}"
        rank = ranks.get(pair, math.inf)
        if rank == 1:
            value = "★ " + value
        return f"**{value}**" if rank <= 3 else value

    columns = [mark(b, any(p[1] == b for p in sweep.ranked)) for b in sweep.engines]
    lines = [f"### {title} {arrow}", "", "| Routing / Engine | " + " | ".join(columns) + " |",
             "|---|" + "---:|" * len(columns)]
    for t in ROUTES.values():
        name = mark(t, any(p[0] == t for p in sweep.ranked))
        lines.append(f"| {name} | " + " | ".join(cell((t, b)) for b in sweep.engines) + " |")
    return "\n".join(lines)


def write_csv(path, sweep, groups):
    first = next(iter(groups.values()))
    fields = list(next(iter(first.values())))
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["scope", "routing", "engine", "comparable", *fields])
        for scope, cells in groups.items():
            for pair, values in cells.items():
                writer.writerow([scope, *pair, comparable(sweep.workload, pair), *[values[k] for k in fields]])


def write_report(sweep, output):
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "summary.csv", sweep, {"pooled": sweep.pooled})
    timing = "Synthetic timings. For testing only." if sweep.timing == "demo" else f"Frontier `{sweep.timing}`"
    sections = [f"# {sweep.workload} · {timing}",
                f"Mean over {len(sweep.seeds)} paired seeds. Each seed pools requests from both windows. "
                f"{len(sweep.ranked)} combinations are ranked. † marks exclusions, ★ the best value, "
                "and bold the top three including ties. Utilization and MFU are diagnostic estimates."]
    for group, fields in METRICS[sweep.workload].items():
        sections.append("## " + group)
        sections.extend(matrix(sweep, sweep.pooled, k) for k in fields)
    if sweep.bands:
        write_csv(output / "by_length.csv", sweep, sweep.bands)
        for band, cells in sweep.bands.items():
            sections.append(f"## {band.capitalize()} inputs")
            sections.extend(matrix(sweep, cells, k) for k in BAND_FIELDS if k != "n")
    (output / "report.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_report(read_results(args.results), args.output)
    print(f"Wrote matrices to {args.output / 'report.md'}")


if __name__ == "__main__":
    main()

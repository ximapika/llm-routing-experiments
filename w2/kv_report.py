"""Paired W2 reports for the two sampling methods and all policy combinations."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean

from metrics.plot import coordinates, pareto
from metrics.report import ENGINES, ROUTES, average, ranking, read_results, write_report
from simulator.matrix import SEEDS
from .kv_sample import METHOD
from .workload import LONG

ARMS = ("control", "grouped")
P90 = "ttft_p90_ms"


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def summarize(sweep, blocks):
    ranks = ranking(sweep, sweep.pooled, P90)
    short = ranking(sweep, sweep.bands["short"], P90)
    long = ranking(sweep, sweep.bands["long"], P90)
    front = pareto(coordinates(sweep))
    result = {}
    for pair, metrics in sweep.pooled.items():
        result[pair] = dict(rank=ranks.get(pair), short_rank=short.get(pair), long_rank=long.get(pair),
                            pareto=(pair in front if pair in ranks else None), **metrics,
                            **{b + "_" + k: v for b, cells in sweep.bands.items()
                               for k, v in cells[pair].items() if k != "n"},
                            **average(blocks[pair], blocks[pair][0].keys()))
    return result


def check_reference(runs, path):
    baseline = json.loads(path.read_text())

    def key(r):
        return r["traffic"], r["batching"], r["seed"]

    index = {key(r): r for r in runs}
    if (len(index) != len(runs) or len(index) != len(baseline["runs"])
            or set(index) != {key(r) for r in baseline["runs"]}):
        raise ValueError("Missing or duplicated baseline combinations")
    for r in baseline["runs"]:
        row = index[key(r)]
        if row["by_input"] != r["by_input"] or not r["metrics"].items() <= row["metrics"].items():
            raise ValueError(f"Original W2 sample did not reproduce {key(r)}")
    print(f"Verified all {len(index)} original trials against {path}")


def paired_tables(output, comparison, n_samples):
    """Show the direction of each change, including all excluded fallback cells."""
    caption = (f"每行按请求抽样 → 长前缀成组抽样，取 {n_samples} 个抽样种子、"
               f"{len(SEEDS)} 个调度种子的均值。† 为 W2 保留的回退、等效或功能不完整的组合，"
               "列出结果但不参与排名。先按分组后的整体 P90 排列可比组合，再列其余组合。")
    latency = ["# W2 · 全部策略对照", "", caption, "",
               "TTFT 均为 P90，单位秒。整体含中等请求。KV 为实际复用 token 比例，达标线为 2 秒。"
               "首位次数按各抽样种子的整体 P90 统计。", "",
               "| 服务 × 引擎 | 排名 | 整体 | 短 | 中 | 长 | KV (%) | 达标 (%) | 首位次数 |",
               "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    blocking = ["# W2 · 短请求等待与长请求重叠", "", caption, "",
                "等待从到达到 Prefill 开始。准入后重叠量为已分配引擎处理长请求的时长，"
                "均值覆盖全部计分短请求，含零等待。重叠占比与紧邻长请求占比均按短请求数计算。"
                "紧邻指长请求完成后立即开始且准入后确有等待。各时间单位为毫秒。", "",
                "| 服务 × 引擎 | 等待 P90 | 准入前均值 | 准入后均值 | 准入后重叠均值 | 重叠占比 (%) | 紧邻长请求 (%) |",
                "|---|---:|---:|---:|---:|---:|---:|"]
    for r in sorted(comparison, key=lambda x: x["new_rank"] or len(comparison) + 1):
        def change(k, scale=1, digits=2):
            return " → ".join(f"{r[arm + k] / scale:.{digits}f}" for arm in ("old_", "new_"))

        name = r["routing"] + " × " + r["engine"] + ("" if r["comparable"] else " †")
        ranks = change("rank", digits=0) if r["comparable"] else "—"
        wins = f"{r['sample_firsts']}/{n_samples}" if r["comparable"] else "—"
        times = [change(prefix + P90, 1000, 3) for prefix in ("", "short_", "middle_", "long_")]
        latency.append("| " + " | ".join([name, ranks, *times, change("kv_reuse_pct"),
                                           change("ttft_pass_pct"), wins]) + " |")
        waits = [change("short_" + k) for k in ("wait_p90_ms", "pre_admit_mean_ms", "post_admit_mean_ms",
                 "post_admit_long_overlap_mean_ms", "post_admit_long_overlap_req_pct", "direct_long_pct")]
        blocking.append("| " + " | ".join([name, *waits]) + " |")
    for filename, lines in (("paired.md", latency), ("blocking.md", blocking)):
        (output / filename).write_text("\n".join(lines) + "\n", encoding="utf-8")


def collect(source, output, seeds, reference=None):
    output.mkdir(exist_ok=True, parents=True)
    merged = {}
    sample_rows, audits = [], []
    all_blocks = {a: defaultdict(list) for a in ARMS}
    common = None
    for seed in seeds:
        folder = source / f"sample-{seed}"
        audit = json.loads((folder / "audit.json").read_text())
        audits.append(dict(sample_seed=seed, **audit))
        for arm in ARMS:
            path = folder / arm / "results.json"
            data = json.loads(path.read_text())
            sweep = read_results(path, "W2")
            sampling = data["source"]["sampling"]
            if (sweep.seeds != list(SEEDS) or sampling["seed"] != seed or
                    sampling["method"] != (METHOD if arm == "grouped" else "request_id_sha256_bottom_k")):
                raise ValueError("Wrong scheduler seeds, sample seed or sampling method")
            if arm == "grouped" and (sampling["candidates"] != audit["candidates"]
                    or sampling["selection"] != audit["selection"]
                    or sampling["long_threshold"] != LONG or sampling["group_prefix_tokens"] != LONG):
                raise ValueError("Grouped sampling metadata disagrees with audit")
            if any(not audit[arm]["bands"][b]["requests"] for b in sweep.bands):
                raise ValueError("Paired W2 comparison requires all three input bands")
            for w, profile in zip(data["windows"], audit[arm]["windows"], strict=True):
                if (w["scored"] != profile["all"]["requests"]
                        or w["scored_input_tokens"] != profile["all"]["input_tokens"]
                        or any(w[b] != profile[b]["requests"] for b in sweep.bands)):
                    raise ValueError("Window counts disagree with sampling audit")
            timing_keys = (("timing_backend", "gpu", "reference_sha256", "interpolation")
                           if data.get("timing_backend") == "frontier_native" else
                           ("timing_sha256", "device_sha256", "mixed_sha256"))
            settings = [data[k] for k in ("mode", "config", "length_routing", "frontier_commit",
                        *timing_keys, "window_ms", "warmup_ms")]
            settings += [sampling["denominator"], audit["candidates"], audit["original"],
                         [w["start_ms"] for w in data["windows"]]]
            if common is not None and settings != common:
                raise ValueError("Mismatched replay settings or source")
            common = settings
            windows = [[w[k] for k in ("requests", "scored", "short", "middle", "long")] for w in data["windows"]]
            if arm == "control":
                original_counts = windows
                if seed == 0 and reference:
                    check_reference(data["runs"], reference)
            elif windows != original_counts:
                raise ValueError("The sampling variants changed the phase or length counts")
            if arm not in merged:
                merged[arm] = {k: data[k] for k in ("workload", "traffic", "batching", "frontier_commit")}
                merged[arm].update(seeds=[], runs=[], mode=data["mode"], sampling=arm,
                                   window_count=len(data["windows"]),
                                   services=len(data["config"]["policy"]["weights"]),
                                   engines_per_service=data["config"]["engines_per_service"])
            target = merged[arm]
            target["seeds"].extend(f"{seed}/{s}" for s in SEEDS)
            blocks = defaultdict(list)
            for r in data["runs"]:
                pair = ROUTES[r["traffic"]], ENGINES[r["batching"]]
                diag = r["blocking"]
                if (diag["short_n"] != r["by_input"]["short"]["n"]
                        or diag["short_wait_p90_ms"] != r["by_input"]["short"]["queue_p90_ms"]):
                    raise ValueError("Short queue diagnostics disagree with replay")
                blocks[pair].append(diag)
                all_blocks[arm][pair].append(diag)
                target["runs"].append(dict(seed=f"{seed}/{r['seed']}", traffic=r["traffic"],
                                            batching=r["batching"], metrics=r["metrics"], by_input=r["by_input"]))
            for pair, row in summarize(sweep, blocks).items():
                sample_rows.append(dict(sample=seed, arm=arm, routing=pair[0], engine=pair[1], **row))

    (output / "sampling.json").write_text(json.dumps(audits, indent=2, allow_nan=False) + "\n")
    write_csv(output / "by_sample.csv", sample_rows)
    summaries = {}
    for arm in ARMS:
        directory = output / arm
        directory.mkdir(exist_ok=True)
        path = directory / "metrics.json"
        path.write_text(json.dumps(merged[arm], allow_nan=False, separators=(",", ":")) + "\n")
        sweep = read_results(path, "W2")
        write_report(sweep, directory)
        doc = directory / "report.md"
        doc.write_text(doc.read_text().replace("paired seeds.", "paired (sample / scheduler) draws."))
        summaries[arm] = summarize(sweep, all_blocks[arm])
        print(directory, len(sweep.pooled), "pairs,", len(sweep.seeds), "draws per pair")

    comparison = []
    index = {(r["sample"], r["arm"], r["routing"], r["engine"]): r for r in sample_rows}
    for pair, current in summaries["grouped"].items():
        base = summaries["control"][pair]
        row = dict(routing=pair[0], engine=pair[1], comparable=pair in sweep.ranked)
        for k in current:
            row["old_" + k], row["new_" + k] = base[k], current[k]
        for k in (P90, "short_" + P90, "long_" + P90, "queue_p90_ms", "kv_reuse_pct",
                  "ttft_pass_pct", "short_post_admit_long_overlap_mean_ms"):
            row["delta_" + k] = current[k] - base[k]
        row["sample_wins_vs_control"] = sum(index[(s, "grouped") + pair][P90] <
                                             index[(s, "control") + pair][P90] for s in seeds)
        row["sample_firsts"] = sum(index[(s, "grouped") + pair]["rank"] == 1 for s in seeds)
        comparison.append(row)
    write_csv(output / "comparison.csv", comparison)
    paired_tables(output, comparison, len(seeds))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Directory of paired sample-N runs")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-seed", type=int, default=0)
    parser.add_argument("--samples", type=int, required=True)
    parser.add_argument("--reference", type=Path, help="Verify seed zero against an archived W2 metrics.json")
    args = parser.parse_args()
    if args.samples <= 0:
        parser.error("Expected at least one paired sample")
    collect(args.source, args.output, range(args.sample_seed, args.sample_seed + args.samples), args.reference)


if __name__ == "__main__":
    main()

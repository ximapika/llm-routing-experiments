"""Compare one complete A100 W2 prefill trial per policy with the same simulation draw.

python3 -B real-machine/w2_report.py RESULTS [--watch-job JOB] [--reference CSV | --length26 | --matrix26]
"""
from __future__ import annotations

import argparse
import csv
from itertools import combinations, product
import json
import math
from pathlib import Path
from statistics import median
import sys
from time import sleep

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from metrics.report import BANDS, BAND_FIELDS, ENGINES, ROUTES, Sweep, comparable, ranking
from w2_input import (COHORT, MASK_SHA256, OFFSET_MS, PACKAGE_SHA256, SAMPLE, SEED,
                      WARMUP_MS, WINDOW_MS)

REFERENCE = (ROOT / "results/a100/single-window/w2-15min-512"
             / f"sample{SAMPLE}-seed{SEED}.csv")
LENGTH26_REFERENCE = REFERENCE.parent.with_name("w2-15min-512-length26-36-48") / REFERENCE.name
LENGTH26 = dict(long_min=26*1024, split=36*1024, short_max=48*1024, weight=5,
                long_services=[1, 2, 3, 4, 5])
# Frozen namespace allocation in w2_controller.priority_trials, independent of execution order.
LENGTH26_EPOCHS = {("Length", name): epoch for epoch, name in enumerate(
    ("Dynamic", "Fixed", "Length", "Cache", "Batch", "Isolated"), start=36)}
SIM = f"sim{SEED}_"
PAIR_SET = {p for p in product(ROUTES.values(), ENGINES.values())
            if p[1] != "Stage" and comparable("W2", p)}
SLO_MS = 2_000
SHORT, LONG = 2_048, 32_768
SCOPES = {"": "整体", "short_": "短", "middle_": "中", "long_": "长"}
P90 = "ttft_p90_ms"
METRICS = tuple(prefix + P90 for prefix in SCOPES)
EXPECTED_BANDS = (619, 677, 919)


def reference(path):
    """Read the paired single-draw table, rejecting pooled or incomplete references."""
    fields = [prefix + metric for prefix in SCOPES for metric in BAND_FIELDS if metric != "n"]
    fields += ["ttft_p50_ms", "ttft_p95_ms", "ttft_p99_ms", "input_tokens_s",
               "completed_rps", "drain_mean_ms", "windows_above_gpu",
               "peak_pinned_tokens", "evicted_blocks", "peak_tokens"]
    refs = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            pair = r["routing"], r["engine"]
            if (int(r["sample"]), int(r["seed"])) != (SAMPLE, SEED):
                raise ValueError(f"Unpaired W2 simulation for {pair}")
            if r["comparable"] != str(pair in PAIR_SET):
                raise ValueError(f"Unexpected comparison flag for {pair}")
            if pair not in PAIR_SET:
                continue
            v = {k: float(r[k]) for k in fields}
            if (pair in refs or any(not math.isfinite(x) or x < 0 for x in v.values())
                    or any(v[k] <= 0 for k in METRICS)
                    or v["windows_above_gpu"] != int(v["peak_pinned_tokens"] > 322_816)
                    or v["peak_tokens"] > 1_750_656):
                raise ValueError(f"Duplicate or invalid W2 simulation for {pair}")
            v["drain_ms"] = v.pop("drain_mean_ms")
            refs[pair] = v
    if set(refs) != PAIR_SET:
        raise ValueError(f"Expected {len(PAIR_SET)} paired W2 simulations, found {len(refs)}")
    return refs


def quantile(values, pct):
    return sorted(values)[(len(values)*pct-1)//100] if values else None


def band(jobs):
    n = len(jobs)
    ttft = [j["first"] - j["planned_ms"] for j in jobs]
    tokens = sum(j["input_tokens"] for j in jobs)
    return dict(requests=n, ttft_p90_ms=quantile(ttft, 90),
                queue_p90_ms=quantile([j["prefill_start"] - j["planned_ms"] for j in jobs], 90),
                prefill_p90_ms=quantile([j["first"] - j["prefill_start"] for j in jobs], 90),
                kv_reuse_pct=100 * sum(j["reused"] for j in jobs) / tokens if n else None,
                ttft_pass_pct=100 * sum(t <= SLO_MS for t in ttft) / n if n else None)


def summarize(jobs):
    """Mirror w2.run.score and band_summary using the scheduled arrival clock."""
    if not jobs or len({j["request_id"] for j in jobs}) != len(jobs):
        raise ValueError("Empty W2 window or duplicate request")
    for j in jobs:
        if not (j.get("prefill_start") is not None and 0 <= j["planned_ms"] < WINDOW_MS
                and j["planned_ms"] <= j["arrival"] <= j["admitted"] <= j["prefill_start"]
                <= j["first"] == j["finish"] < math.inf and j["first"] > j["admitted"]
                and j["generated"] == j["output_tokens"] == 1
                and 0 <= j["reused"] < j["input_tokens"]):
            raise ValueError(f"Invalid W2 prefill record for {j['request_id']}")
    scored = [j for j in jobs if j["planned_ms"] >= WARMUP_MS]
    if not scored:
        raise ValueError("No scored arrivals")
    completed = [j for j in jobs if WARMUP_MS <= j["first"] < WINDOW_MS]
    seconds = (WINDOW_MS-WARMUP_MS)/1000
    ttft = [j["first"] - j["planned_ms"] for j in scored]
    late = [j["arrival"] - j["planned_ms"] for j in scored]
    out = dict(**band(scored), completed=len(completed), completed_rps=len(completed)/seconds,
               input_tokens_s=sum(j["input_tokens"] for j in completed)/seconds,
               scored_input_tokens=sum(j["input_tokens"] for j in scored),
               drain_ms=max(0, max(j["first"] for j in jobs) - WINDOW_MS),
               late_p99_ms=quantile(late, 99), late_max_ms=max(late),
               received_ttft_p90_ms=quantile([j["first"] - j["arrival"] for j in scored], 90),
               preemptions=sum(j.get("preemptions", 0) for j in scored),
               preempted_requests=sum(j.get("preemptions", 0) > 0 for j in scored),
               recomputed_tokens=sum(j.get("recomputed", 0) for j in scored),
               host_load_tokens=sum(j.get("external", 0) for j in scored))
    for pct in (50, 95, 99):
        out[f"ttft_p{pct}_ms"] = quantile(ttft, pct)
    grouped = {b: [] for b in BANDS}
    for job in scored:
        n = job["input_tokens"]
        grouped["short" if n <= SHORT else "long" if n >= LONG else "middle"].append(job)
    for name, group in grouped.items():
        out.update({name+"_"+k: v for k, v in band(group).items()})
    return out


def check_trial(doc, path):
    meta = dict(workload="w2", window=0, sample=SAMPLE, seed=SEED, warmup_ms=WARMUP_MS,
                end_ms=WINDOW_MS, offset_ms=OFFSET_MS, package=PACKAGE_SHA256,
                mask=MASK_SHA256, host_gib=512)
    cfg = dict(token_limit=322_816, cache_tokens=1_750_656, engines_per_service=2,
               request_limit=32, multi_prefill=True, slo_ttft_ms=SLO_MS)
    policy = dict(weights=[1]*6, revised=True, estimated=True, reported=True,
                  report_ms=1000, report_delay_ms=0, prefix_ttl_ms=900_000)
    if (any(doc.get(k) != v for k, v in meta.items())
            or any(doc["config"].get(k) != v for k, v in cfg.items())
            or any(doc["config"]["policy"].get(k) != v for k, v in policy.items())):
        raise ValueError(f"Unexpected W2 configuration in {path}")
    jobs = doc["jobs"]
    live = summarize(jobs)
    cohort = (len(jobs), live["requests"], sum(j["input_tokens"] for j in jobs),
              live["scored_input_tokens"], sum(j["output_tokens"] for j in jobs))
    if (cohort != COHORT or tuple(live[b+"_requests"] for b in BANDS) != EXPECTED_BANDS
            or doc["stats"]["finished"] != len(jobs) or doc["stats"]["outputs"] != len(jobs)):
        raise ValueError(f"Incorrect W2 cohort in {path}: {cohort}")
    return live


def compare_rows(directory, refs, *, length26=False, matrix26=False):
    rows = {}
    epochs = set()
    for path in sorted(directory.glob("*/w0.json")):
        doc = json.loads(path.read_bytes())
        pair = ROUTES[doc["traffic"]], ENGINES[doc["batching"]]
        epoch = doc.get("epoch")
        if (pair not in refs or pair in rows or path.parent.name != "-".join(pair)
                or type(epoch) is not int or epoch in epochs):
            raise ValueError(f"Unexpected or duplicate W2 trial in {path}")
        variant = length26 or (matrix26 and pair[0] == "Length")
        if variant:
            policy = doc["config"]["policy"]
            if (doc.get("length_routing") != LENGTH26 or LENGTH26_EPOCHS.get(pair) != epoch
                    or policy.get("length_split") != 24576 or policy.get("length_affinity_weight") != 5):
                raise ValueError(f"Unexpected W2 Length 26K/36K/48K trial in {path}")
        elif "length_routing" in doc or epoch not in range(len(PAIR_SET)):
            raise ValueError(f"Unexpected W2 baseline trial in {path}")
        epochs.add(epoch)
        row = dict(routing=pair[0], engine=pair[1], epoch=epoch,
                   sample=SAMPLE, seed=SEED, dram_gib=512, **check_trial(doc, path))
        if length26 or matrix26:
            row["length_routing"] = "26K/36K/48K" if variant else ""
        for k in ("steps", "multi_prefill", "mismatches", "empty_steps", "max_waiting", "preemptions"):
            row[k+"_all"] = doc["stats"].get(k, 0)
        row["peak_gpu_kv_pct"] = 100 * max(doc["peak"].values())
        row.update({SIM+k: v for k, v in refs[pair].items()})
        for k in METRICS:
            row["error_pct_"+k] = 100*(refs[pair][k]/row[k]-1)
        rows[pair] = row

    # Use the same tie tolerance as the archived W2 rankings (1e-12).
    for data, source, target in ((refs, "", SIM+"global_rank_"), (rows, "", "rank_"),
                                 (rows, SIM, SIM+"rank_")):
        sweep = Sweep("W2", [SEED], [], "", data, {})
        for k in METRICS:
            ranks = ranking(sweep, data, source+k)
            for p, row in rows.items():
                row[target+k] = ranks[p]
    return sorted(rows.values(), key=lambda r: r[P90])


def label(r):
    return r["routing"]+" × "+r["engine"]


def paired(r, k, scale=1, digits=2):
    return " / ".join(f"{r[p+k]/scale:.{digits}f}" for p in ("", SIM))


def markdown(rows, *, matrix26=False):
    revised = "length_routing" in rows[0]
    progress = f"已完成 **{len(rows)}/{len(PAIR_SET)}** 组。"
    if matrix26:
        progress += "Traffic layer 的 Length 统一采用 26K/36K/48K，Request layer 保持 24K 分界。"
    elif revised:
        progress = (f"新版 Length（26K/36K/48K）独立实测 **{len(rows)}** 组。"
                    "仅调整 Traffic layer，Request layer 保持 24K 分界。单独配对新版模拟，原矩阵保留。")
    lines = ["# A100 W2 · 6 个服务 × 2 个 TP8 预填引擎", "",
             progress + "每组仅计一次完整实测。"
             f"配对模拟与实测均使用样本 {SAMPLE}、调度种子 {SEED}，每引擎 512 GiB 主机 KV。"
             "该结果仅描述本轮回放。", "",
             f"按原速回放 1/41 长前缀分组样本的前 15 分钟，共 {COHORT[0]:,} 条请求。"
             f"预热 120 秒，按计划到达选取后 780 秒内的 {COHORT[1]:,} 条请求，跟踪至排空。"
             "真机只生成首个 token，不含跨池传输和后续解码。"
             f"短（≤2,048 token）、中、长（≥32,768 token）各 {EXPECTED_BANDS[0]}、"
             f"{EXPECTED_BANDS[1]}、{EXPECTED_BANDS[2]} 条。", "",
             "## TTFT P90 一致性", "",
             "只在已完成的策略中两两比较，剔除并列。相对误差以实测为分母。", "",
             "| 请求 | 两两排序一致 | 绝对相对误差中位数 | 误差在 10% 内 |",
             "|---|---:|---:|---:|"]
    for prefix, title in SCOPES.items():
        k = prefix + P90
        a, b = "rank_"+k, SIM+"rank_"+k
        signs = [(r[a]-s[a])*(r[b]-s[b]) for r, s in combinations(rows, 2)
                 if r[a] != s[a] and r[b] != s[b]]
        wins = sum(v > 0 for v in signs)
        rank = f"{wins}/{len(signs)} ({wins/len(signs):.1%})" if signs else "—"
        errors = [abs(r["error_pct_"+k]) for r in rows]
        within = sum(abs(r[k]-r[SIM+k]) <= .1*r[k] for r in rows)
        lines.append(f"| {title} | {rank} | {median(errors):.1f}% | {within}/{len(rows)} |")

    lines += ["", "## TTFT P90（秒）", "",
              "按实测整体 TTFT P90 排序，成对数值均为实测 / 模拟。名次只比较已完成的组合。", "",
              "| 策略 | 整体 | 短 | 中 | 长 | 整体名次 | 短名次 | 中名次 | 长名次 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        values = [paired(r, k, 1000, 3) for k in METRICS]
        ranks = [paired(r, "rank_"+k, digits=0) for k in METRICS]
        lines.append("| "+" | ".join([label(r), *values, *ranks])+" |")

    pairs = {(r["routing"], r["engine"]): r for r in rows}
    if ("Length", "Dynamic") in pairs and ("Cache", "Dynamic") in pairs:
        length, cache = pairs["Length", "Dynamic"], pairs["Cache", "Dynamic"]
        lines += ["", "## 固定 Dynamic，从 Cache 改为 Length", "",
                  "负数表示延迟降低。", "", "| TTFT P90 | 实测变化 | 模拟变化 |",
                  "|---|---:|---:|"]
        for prefix, title in SCOPES.items():
            ks = [p+prefix+P90 for p in ("", SIM)]
            values = [f"{length[k]/cache[k]-1:+.2%}" for k in ks]
            lines.append("| "+" | ".join([title, *values])+" |")

    lines += ["", "## 排队、预填和复用", "",
              "控制器以首个预填步骤的报告到达时间减去该步时长估算预填开始时刻。"
              "排队从计划到达算起。各分位数独立计算。复用率以输入 token 加权。", ""]
    for prefix, title in SCOPES.items():
        lines += [f"### {title}请求", "",
                  "| 策略 | 排队 P90（秒） | 预填 P90（秒） | KV 复用率（%） | TTFT ≤ 2 秒（%） |",
                  "|---|---:|---:|---:|---:|"]
        for r in rows:
            cols = [paired(r, prefix+k, 1000, 3) for k in ("queue_p90_ms", "prefill_p90_ms")]
            cols += [paired(r, prefix+k) for k in ("kv_reuse_pct", "ttft_pass_pct")]
            lines.append("| "+" | ".join([label(r), *cols])+" |")
        lines.append("")

    lines += ["## 运行与排空", "",
              "吞吐按首 token 在计分期内返回的请求统计。迟发为控制器接收相对计划到达的延迟。"
              "真机抢占和峰值含预热与排空。模拟超限指活动和预留 KV 超过 322,816 token。", "",
              ("| 缓存编号 " if revised else "| 次序 ") +
              "| 策略 | 完成请求/秒 | 输入 token/秒 | 排空（秒） | 迟发 P99（ms） | 真机抢占 | 账本差异帧 | 真机 GPU KV 峰值 | 模拟超限 |",
              "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in sorted(rows, key=lambda v: v["epoch"]):
        index = r["epoch"] if revised else r["epoch"] + 1
        lines.append(f'| {index} | {label(r)} | {paired(r,"completed_rps")} | '
                     f'{paired(r,"input_tokens_s",digits=0)} | {paired(r,"drain_ms",1000)} | '
                     f'{r["late_p99_ms"]:.2f} | {r["preemptions_all"]} | {r["mismatches_all"]} | '
                     f'{r["peak_gpu_kv_pct"]:.1f}% | {"是" if r[SIM+"windows_above_gpu"] else "否"} |')
    lines += ["", f"[完整数据](summary.csv) 的 `{SIM}` 列来自同样本、同种子的模拟，"
              f"`{SIM}global_rank_` 列在全 36 组内排名。"
              "`error_pct_` 为模拟相对实测的百分比偏差，正值表示高估。"
              "[缓存核查](cache_audit.csv) 由独立任务更新。"]
    return "\n".join(lines)+"\n"


def publish(directory, refs, *, length26=False, matrix26=False):
    rows = compare_rows(directory, refs, length26=length26, matrix26=matrix26)
    if not rows:
        raise ValueError("No completed W2 trials")
    content = markdown(rows, matrix26=matrix26)
    with (directory/"summary.csv.tmp").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (directory/"summary.csv.tmp").replace(directory/"summary.csv")
    (directory/"report.md.tmp").write_text(content, encoding="utf-8")
    (directory/"report.md.tmp").replace(directory/"report.md")
    print(directory/"report.md", len(rows), "completed pairs", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--reference", type=Path, default=REFERENCE)
    source.add_argument("--length26", action="store_true",
                        help="Report independent Length 26K/36K/48K trials with their paired simulation")
    source.add_argument("--matrix26", action="store_true",
                        help="Report all W2 pairs with 26K/36K/48K applied to Length traffic only")
    parser.add_argument("--watch-job", type=Path, help="Refresh until JOB/stop appears")
    args = parser.parse_args()
    refs = reference(LENGTH26_REFERENCE if args.length26 or args.matrix26 else args.reference)
    if args.watch_job is None:
        publish(args.directory, refs, length26=args.length26, matrix26=args.matrix26)
        return
    last = set()
    while True:
        stopped = (args.watch_job/"stop").exists()
        ready = set(args.directory.glob("*/w0.json"))
        if ready and ready != last:
            publish(args.directory, refs, length26=args.length26, matrix26=args.matrix26)
            last = ready
        if stopped:
            break
        sleep(10)


if __name__ == "__main__":
    main()

"""Report one 15-minute A100 W1 replay per strategy against the paired 512 GiB simulation.

python3 -B true-machine/w1_report.py results15 --reference result.json.gz --watch-job JOB
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from pathlib import Path
from statistics import median
import sys
from time import sleep

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from metrics.report import ENGINES, ROUTES, comparable
from w1_input import (COHORT, MASK_SHA256, OFFSET_MS, PACKAGE_SHA256, SAMPLE,
                      WARMUP_MS, WINDOW_MS)

REFERENCE = ROOT.parent / "outputs/a100-w1-kv80-15min-20261229-samples/result.json.gz"
SEED = 7
GPU_TOKENS = 322_816
TOTAL_TOKENS = 1_750_656
LATENCIES = (("ttft_p90_ms", "TTFT P90"), ("tpot_p90_ms", "TPOT P90"))


def quantile(values, pct):
    return sorted(values)[(len(values)*pct-1)//100] if values else None


def summarize(jobs):
    """Mirror w1.run.run_window with the original arrival clock for latency."""
    if not jobs or len({j["request_id"] for j in jobs}) != len(jobs):
        raise ValueError("Empty window or duplicate request")
    for j in jobs:
        if not (0 <= j["planned_ms"] < WINDOW_MS and
                j["planned_ms"] <= j["arrival"] <= j["admitted"] < j["first"]
                <= j["finish"] < math.inf and j["generated"] == j["output_tokens"] > 0
                and 0 <= j["reused"] < j["input_tokens"]):
            raise ValueError(f"Invalid job times, lengths or reuse for {j['request_id']}")
    scored = [j for j in jobs if WARMUP_MS <= j["planned_ms"]]
    if not scored:
        raise ValueError("No scored arrivals")
    completed = [j for j in jobs if WARMUP_MS <= j["finish"] < WINDOW_MS]
    seconds = (WINDOW_MS-WARMUP_MS)/1000
    ttft = [j["first"]-j["planned_ms"] for j in scored]
    tpot = [(j["finish"]-j["first"])/(j["generated"]-1) for j in scored if j["generated"] > 1]
    e2e = [j["finish"]-j["planned_ms"] for j in scored]
    late = [j["arrival"]-j["planned_ms"] for j in scored]
    n = len(scored)
    passed = sum(t <= 2000 and (j["generated"] == 1 or
                 (j["finish"]-j["first"])/(j["generated"]-1) <= 100) for t,j in zip(ttft, scored))
    out = dict(requests=n, completed=len(completed), tpot_samples=len(tpot),
               preemptions=sum(j.get("preemptions",0) for j in scored),
               preempted_requests=sum(j.get("preemptions",0)>0 for j in scored),
               recomputed_tokens=sum(j.get("recomputed",0) for j in scored),
               host_load_tokens=sum(j.get("external",0) for j in scored),
               scored_input_tokens=sum(j["input_tokens"] for j in scored),
               completed_rps=len(completed)/seconds,
               output_tokens_s=sum(j["generated"] for j in completed)/seconds,
               kv_reuse_pct=100*sum(j["reused"] for j in scored)/sum(j["input_tokens"] for j in scored),
               prefix_hit_pct=100*sum(j["reused"] > 0 for j in scored)/n,
               slo_pct=100*passed/n, ttft_pass_pct=100*sum(t <= 2000 for t in ttft)/n,
               tpot_pass_pct=100*sum(t <= 100 for t in tpot)/len(tpot) if tpot else None,
               drain_ms=max(0, max(j["finish"] for j in scored)-WINDOW_MS),
               late_p99_ms=quantile(late,99), late_max_ms=max(late),
               received_ttft_p90_ms=quantile([j["first"]-j["arrival"] for j in scored],90))
    for metric, data, levels in (("ttft",ttft,(50,90,95,99)), ("tpot",tpot,(90,95,99)),
                                 ("e2e",e2e,(95,))):
        for p in levels:
            out[f"{metric}_p{p}_ms"] = quantile(data,p)
    # The coordinator estimates prefill start using receipt time minus step duration.
    if all(j.get("prefill_start") is not None for j in scored):
        out["queue_p90_ms"] = quantile([j["prefill_start"]-j["planned_ms"] for j in scored],90)
        out["prefill_p90_ms"] = quantile([j["first"]-j["prefill_start"] for j in scored],90)
    return out


def check_config(cfg):
    expected = dict(token_limit=GPU_TOKENS, cache_tokens=TOTAL_TOKENS, engines_per_service=4,
                    multi_prefill=True, request_limit=32, slo_ttft_ms=2000, slo_tpot_ms=100)
    if (any(cfg.get(k) != v for k,v in expected.items()) or
            cfg.get("policy",{}).get("weights") != [1,1,1]):
        raise ValueError("Expected a 3×4 A100 W1 replay with 512 GiB of host KV per engine")


def reference(path):
    """Select only sample 5, seed 7. The archive also contains samples 4 and 7."""
    with gzip.open(path) as f:
        data = json.load(f)
    expected = dict(workload="w1", rate=1, retained=.8, window_ms=WINDOW_MS,
                    warmup_ms=WARMUP_MS, inputs_sha256=PACKAGE_SHA256, masks_sha256=MASK_SHA256,
                    cache_tokens_by_gib={"512": TOTAL_TOKENS})
    if (any(data.get(k) != v for k,v in expected.items()) or
            (SAMPLE, OFFSET_MS, WINDOW_MS, WARMUP_MS) != (5, 300_000, 900_000, 120_000)):
        raise ValueError("Unexpected W1 sample or simulation configuration")
    check_config(data["config"])
    w = data["windows"][SAMPLE]
    source = data["baseline_windows"][SAMPLE]
    if (w["start_ms"] != source["start_ms"] + OFFSET_MS or w["end_ms"] != source["end_ms"]
            or w["end_ms"]-w["start_ms"] != WINDOW_MS or
            (w["requests"],w["scored_requests"],w["input_tokens"],w["scored_input_tokens"],
             w["output_tokens"]) != COHORT):
        raise ValueError("Unexpected sampled W1 window")
    refs = {}
    for r in data["runs"]:
        if (r["sample"],r["seed"],r["dram_gib"]) != (SAMPLE, SEED, 512):
            continue
        key = r["traffic"], r["batching"]
        if key in refs or not comparable("W1",(ROUTES[key[0]],ENGINES[key[1]])):
            raise ValueError(f"Duplicate or unexpected simulation for {key}")
        win, = r["windows"]
        c = win["counts"]
        if ((c["finished"],c["requests"],c["tokens"],c["decoded"]+c["finished"])
                != (COHORT[0],COHORT[1],COHORT[3],COHORT[4])):
            raise ValueError(f"Simulation cohort mismatch for {key}")
        # Only the run-level metrics include TPOT P90 and queue/prefill P90.
        refs[key] = dict(r["metrics"], ttft_pass_pct=100*c["ttft_pass"]/c["requests"],
                         tpot_pass_pct=100*c["tpot_pass"]/c["tpot_samples"],
                         tpot_samples=c["tpot_samples"], drain_ms=win["drain_ms"],
                         multi_prefill_all=win["timing"]["multi_prefill_steps"],
                         evicted_pages=win["evictions"], **win["kv_audit"])
    if len(refs) != 56:
        raise ValueError(f"Expected 56 paired simulations, found {len(refs)}")
    return refs


def compare_rows(directory, refs):
    rows = []
    for path in sorted(directory.glob("*/w0.json")):
        doc = json.loads(path.read_text())
        pair = doc["traffic"],doc["batching"]
        if pair not in refs:
            raise ValueError(f"No paired simulation for {path}")
        labels = ROUTES[pair[0]],ENGINES[pair[1]]
        expected = dict(window=0, seed=SEED, sample=SAMPLE, warmup_ms=WARMUP_MS, end_ms=WINDOW_MS,
                        offset_ms=OFFSET_MS, host_gib=512, package=PACKAGE_SHA256, mask=MASK_SHA256)
        if path.parent.name != "-".join(labels) or any(doc.get(k) != v for k,v in expected.items()):
            raise ValueError(f"Unexpected W1 trial in {path}")
        check_config(doc["config"])
        jobs = doc["jobs"]
        live = summarize(jobs)
        sim = refs[pair]
        cohort = (len(jobs),live["requests"],sum(j["input_tokens"] for j in jobs),
                  live["scored_input_tokens"],sum(j["output_tokens"] for j in jobs))
        if cohort != COHORT or live["tpot_samples"] != sim["tpot_samples"]:
            raise ValueError(f"Incorrect W1 cohort in {path}: {cohort}")
        row = dict(routing=labels[0],engine=labels[1],sample=SAMPLE,seed=SEED,dram_gib=512,
                   epoch=doc["epoch"],**live)
        for k in ("steps","multi_prefill","mismatches","empty_steps","max_waiting","preemptions"):
            row[k+"_all"] = doc["stats"].get(k,0)
        row["peak_gpu_kv_pct"] = 100*max(doc["peak"].values())
        row.update({"sim7_"+k: v for k,v in sim.items()})
        for k,_ in LATENCIES:
            row["error_pct_"+k] = 100*(sim[k]/live[k]-1) if live[k] else None
            row["sim7_global_rank_"+k] = 1 + sum(r[k] < sim[k] for r in refs.values())
        rows.append(row)
    # Compare ranks within the same completed set, with equal values sharing a rank.
    for row in rows:
        for k,_ in LATENCIES:
            for prefix in ("","sim7_"):
                key = prefix+k
                row[prefix+"rank_"+k] = 1 + sum(r[key] < row[key] for r in rows)
    return sorted(rows,key=lambda r:r["ttft_p90_ms"])


def label(row):
    return row["routing"]+" × "+row["engine"]


def show(r,k,scale=1,precision=2):
    return f"{r[k]/scale:.{precision}f}" if r.get(k) is not None else "—"


def markdown(rows):
    lines = ["# A100 W1 · 每引擎 512 GiB 主机 KV", "",
             f"已完成 **{len(rows)}/56** 组。每组只计一次完整实测，模拟与真机均固定样本 5、调度种子 7。"
             "该样本根据已有模拟结果筛选，结论仅适用于本次回放。", "",
             f"对原始 20 分钟按共享前缀分组抽样 80%，取最后 15 分钟的 {COHORT[0]:,} 条请求。"
             "北京时间 10:35–10:50，按原速从空缓存回放，前 120 秒预热。"
             f"按计划到达选取后 780 秒内的 {COHORT[1]:,} 条请求，跟踪至排空。"
             "单 token 输出不计 TPOT，吞吐按计分区间内的完成量计算。", "",
             "## 模拟与实测的一致性", "",
             "在已完成的组合内两两比较快慢，剔除并列。预测偏差为模拟值除以实测值再减一，正值表示高估。", "",
             "| 指标 | 排序一致 | 绝对相对误差中位数 | 误差在 10% 内 |",
             "|---|---:|---:|---:|"]
    for metric,name in LATENCIES:
        vals = [(r[metric],r["sim7_"+metric]) for r in rows]
        signs = [(a-x)*(b-y) for i,(a,b) in enumerate(vals) for x,y in vals[:i] if a!=x and b!=y]
        errors = [abs(b/a-1)*100 for a,b in vals if a]
        wins = sum(x>0 for x in signs)
        rank = f"{wins}/{len(signs)} ({100*wins/len(signs):.1f}%)" if signs else "—"
        typical = f"{median(errors):.1f}%" if errors else "—"
        within = sum(abs(b-a) <= a*.1 for a,b in vals if a)
        lines.append(f"| {name} | {rank} | {typical} | {within}/{len(errors)} |")
    lines.append("")

    pairs = {(r["routing"], r["engine"]): r for r in rows}
    if ("Cache", "Cache") in pairs and ("Weighted", "Fixed") in pairs:
        cache = pairs["Cache", "Cache"]
        fixed = pairs["Weighted", "Fixed"]
        lines += ["## Cache × Cache 相对 Weighted × Fixed", "",
                  "延迟变化为负值表示耗时降低，复用率和达标率用百分点表示。", "",
                  "| 指标 | 真机变化 | 同种子模拟变化 |", "|---|---:|---:|"]
        for k, title in (*LATENCIES, ("kv_reuse_pct", "KV 复用率"), ("slo_pct", "联合达标率")):
            changes = []
            for name in (k, "sim7_"+k):
                a, b = cache[name], fixed[name]
                if k.endswith("_pct"):
                    changes.append(f"{a-b:+.2f}")
                else:
                    changes.append(f"{100*(a/b-1):+.2f}%" if b else "—")
            lines.append(f"| {title} | {changes[0]} | {changes[1]} |")
        lines.append("")

    lines += ["## 延迟对照", "",
              "按实测 TTFT P90 排序，每格依次为实测 / 模拟。名次只在已完成的组合中计算。", "",
              "| 策略 | TTFT 名次 | TTFT P90（秒） | 偏差 | TPOT 名次 | TPOT P90（ms/token） | 偏差 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        cols = [label(r)]
        for k,unit,p in (("ttft_p90_ms",1000,3),("tpot_p90_ms",1,2)):
            cols.append(f'{r["rank_"+k]} / {r["sim7_rank_"+k]}')
            cols.append(show(r,k,unit,p)+" / "+show(r,"sim7_"+k,unit,p))
            err = r["error_pct_"+k]
            cols.append(f"{err:+.1f}%" if err is not None else "—")
        lines.append("| "+" | ".join(cols)+" |")
    lines += ["", "## 首 token 前的排队与预填", "",
              "每格为实测 / 模拟，单位为秒。按 TTFT P90 相对偏差的绝对值从大到小排列。"
              "实测用控制器收到首个预填步骤报告的时间减去该步时长，估算预填开始时间。"
              "各列分位数独立计算，排队和预填的 P90 不能直接相加得到 TTFT P90。", "",
              "| 策略 | 排队 P90 | 预填 P90 | TTFT P90 | TTFT P99 |",
              "|---|---:|---:|---:|---:|"]
    for r in sorted(rows, key=lambda v: -abs(v["error_pct_ttft_p90_ms"] or 0)):
        keys = ("queue_p90_ms", "prefill_p90_ms", "ttft_p90_ms", "ttft_p99_ms")
        cells = [show(r,k,1000,3)+" / "+show(r,"sim7_"+k,1000,3) for k in keys]
        lines.append("| "+" | ".join([label(r),*cells])+" |")
    lines += ["", "## 缓存、吞吐与达标率", "",
              "每格为实测 / 模拟。联合达标要求 TTFT ≤ 2 秒且 TPOT ≤ 100 ms/token，"
              "单 token 请求仅检查 TTFT。", "",
              "| 策略 | KV 复用率（%） | 完成请求/秒 | 输出 token/秒 | 联合达标（%） |",
              "|---|---:|---:|---:|---:|"]
    for r in rows:
        keys = ("kv_reuse_pct","completed_rps","output_tokens_s","slo_pct")
        cells = [show(r,k)+" / "+show(r,"sim7_"+k) for k in keys]
        lines.append("| "+" | ".join([label(r),*cells])+" |")
    lines += ["", "## 调度诊断", "",
              "抢占、重算和主机加载按实测计分请求汇总。主机加载量取 LMCache 调度元数据。"
              "多预填步数、账本差异和峰值含预热。模拟超限表示至少一次固定 KV 超过 322,816 token，"
              "相关组合仍参与排名。", "",
              "| 策略 | 抢占次数 | 重算 tokens | 主机加载 tokens | 多预填步数（实测 / 模拟） | 账本差异帧 | 实测 GPU KV 峰值 | 模拟超限 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f'| {label(r)} | {r["preemptions"]} | {r["recomputed_tokens"]} | '
                     f'{r["host_load_tokens"]} | {r["multi_prefill_all"]} / {r["sim7_multi_prefill_all"]} | '
                     f'{r["mismatches_all"]} | {r["peak_gpu_kv_pct"]:.1f}% | '
                     f'{"是" if r["sim7_above_gpu_checks"] else "否"} |')
    lines += ["", "## 运行顺序与排空", "",
              "| 次序 | 策略 | 迟发 P99（ms） | 实测 / 模拟排空（秒） |","|---:|---|---:|---:|"]
    for r in sorted(rows,key=lambda row:row["epoch"]):
        lines.append(f'| {r["epoch"]+1} | {label(r)} | {show(r,"late_p99_ms")} | '
                     f'{show(r,"drain_ms",1000)} / {show(r,"sim7_drain_ms",1000)} |')
    lines += ["", "[完整对照表](summary.csv) 另列模拟全 56 组排名、控制器收单起算的 TTFT P90、"
              "排队与预填估算值。迟发为控制器收单相对计划到达的延迟。", "",
              "[逐组缓存核查](cache_audit.csv) 由独立任务更新，检查各引擎重置、首请求命中及同窗前缀来源。"]
    return "\n".join(lines)+"\n"


def publish(directory, refs):
    rows = compare_rows(directory, refs)
    if not rows:
        raise ValueError("No completed W1 trials")
    csv_path = directory / "summary.csv"
    with csv_path.with_suffix(".csv.tmp").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    csv_path.with_suffix(".csv.tmp").replace(csv_path)
    path = directory / "report.md"
    content = markdown(rows)
    interrupted = sorted(directory.parent.glob("jobs/w15*/interrupted/*/w0.started"))
    if interrupted:
        content += "\n## 重建时中断的回放\n\n中断记录不计分。重建后从空缓存重新回放该组，只有完整结果进入上表。\n\n"
        for marker in interrupted:
            attempt = marker.parents[2].name
            name = marker.parent.name.replace("-", " × ")
            content += f"- {name}，[{attempt} 开始记录](../{marker.relative_to(directory.parent)})\n"
    path.with_suffix(".md.tmp").write_text(content, encoding="utf-8")
    path.with_suffix(".md.tmp").replace(path)
    print(path, len(rows), "completed pairs",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--reference",type=Path,default=REFERENCE,help="Paired result.json.gz")
    parser.add_argument("--watch-job",type=Path,help="Update as trials finish until this job stops")
    args = parser.parse_args()
    refs = reference(args.reference)
    if args.watch_job is None:
        publish(args.directory,refs)
        return
    last = set()
    while True:
        stopped = (args.watch_job/"stop").exists()
        ready = set(args.directory.glob("*/w0.json"))
        if ready and ready != last:
            publish(args.directory,refs)
            last = ready
        if stopped:
            break
        sleep(10)


if __name__ == "__main__":
    main()

"""Rebuild the two latency and two KV matrices, and paired comparisons, from seed rows."""
import csv
import math
from itertools import product
from statistics import fmean
from pathlib import Path

ROOT = Path(__file__).resolve().parent
P = ('PD','Dynamic','Fixed','Length','Cache','Sticky','Isolated','Batch')
D = ('Length','Cache','Dynamic','Fixed','TPS','Sticky','Isolated','Batch')
LIMIT = 322816

def read(name):
    with (ROOT/name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def key(row):
    return row['P'], row['D']

def number(row, name):
    return float(row[name])

def pack():
    data=read('summary.csv')
    cells={key(r):r for r in data}
    raw=read('runs.csv')
    runs={(r['P'],r['D'],int(r['seed'])):r for r in raw}
    seeds=range(7,98,10)
    assert len(runs)==len(raw)==640 and runs.keys()==set(product(P,D,seeds))
    assert len(data)==len(cells)==64 and cells.keys()==set(product(P,D))
    assert all(r['trace']=='plusB' and float(r['pct'])==35 for r in raw)
    for k,r in cells.items():
        g=[runs[k+(s,)] for s in seeds]
        assert max(max(int(x['p_peak']),int(x['d_peak'])) for x in g)==int(r['kv_max'])
        assert sum(max(int(x['p_peak']),int(x['d_peak']))>LIMIT for x in g)==int(r['kv_over'])
        for field in ('ttft90','p99_ms','p_hit','d_hit','transfer_mean_ms','p_wait90','pure99'):
            assert math.isclose(number(r,field),fmean(number(t,field) for t in g),rel_tol=1e-12)
    return cells,runs

def coordinate(r):
    return number(r,'ttft90'),number(r,'p99_ms')

def frontier(cells):
    eligible={k:coordinate(r) for k,r in cells.items() if int(r['kv_over'])==0}
    return {k for k,(x,y) in eligible.items()
            if not any(a<=x and b<=y and (a<x or b<y) for a,b in eligible.values())}

def main():
    cells,runs=pack()
    front=frontier(cells)
    eligible={k:r for k,r in cells.items() if not int(r['kv_over'])}
    by_x=sorted(front,key=lambda k:coordinate(cells[k]))
    with (ROOT/'pareto.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['prefill','decode','ttft_p90_s','tpot_p99_ms_per_token','kv_over','pareto'])
        for k,r in cells.items():
            w.writerow([*k,*coordinate(r),int(r['kv_over']),int(k in front)])
    assert all(min(D,key=lambda d:float(cells[p,d]['p99_ms']))=='Cache' for p in P)
    assert all({float(cells[p,d]['ttft90']) for d in D[:6]}=={float(cells[p,'Cache']['ttft90'])} for p in P)
    assert all(float(runs[p,'Cache',s]['p99_ms']) < float(runs[p,'Dynamic',s]['p99_ms'])
               for s in range(7,98,10) for p in P)
    gains=[100*(1-float(cells[p,'Cache']['p99_ms'])/float(cells[p,'Dynamic']['p99_ms'])) for p in P]
    head=['# W3 · Qwen-Plus B 的 Prefill 与 Decode 路由',
          '', '**A100 原生模拟，6P + 6D，每引擎 TP8。** 按原速 35% 回放，保留全部 3,199 条请求。每个组合重复 10 个调度种子，64 个组合共 640 次。策略顺序为 Prefill × Decode。',
          '', '[延迟矩阵](paper-matrices/w3-plusB-latency.png) · [复用率矩阵](paper-matrices/w3-plusB-reuse.png) · [散点图](pareto.png) · [结果汇总](summary.csv) · [逐种子数据](runs.csv) · [全部矩阵](matrices.csv) · [配对对照](paired.csv) · [输入统计](source.json)',
          '', '## 主要发现','',
          f'**固定任一 Prefill 策略，Decode 选 Cache 时的 TPOT P99 均最低。** 与 Dynamic 相比，8 行的降幅为 {min(gains):.2f}%–{max(gains):.2f}%。每行的 10 个配对种子均同向。Fixed 与 Dynamic 在该配置下重合，不能把各行当成独立实验。所有帕累托前沿组合都采用 Cache 作为 Decode 策略。',
          '', 'Prefill 选 Cache 时，除 Decode 为 Batch 或 Isolated 的两列外，其余六列 TTFT P90 均为 1.501 秒，并列最低。Cache × Cache 在这六组中 TPOT P99 最低。Dynamic × Cache 和 Fixed × Cache 进一步将 TPOT P99 降至 39.24 ms/token，代价是 TTFT P90 增至 3.681 秒。',
          '', 'Cache × Cache 的平均 Decode 批大小为 2.39，平均槽位占用率为 7.32%。这一负载下的结果适合分析前缀复用和传输开销，对高并发 Decode 负载均衡的代表性有限。',
          '', '## 延迟和显存','',
          f'共有 {len(eligible)}/64 个组合在十次回放中均未超过单引擎 GPU KV 水位 {LIMIT:,} token。以下前沿只比较这些组合的 TTFT P90 和 TPOT P99，两个指标都越低越好。相同坐标在表中保留全部策略名，图中合并为一个点。', '',
          '| Prefill × Decode | TTFT P90（秒） | TPOT P99（ms/token） | P 复用率 | D 复用率 | KV 峰值（token） |',
          '|---|---:|---:|---:|---:|---:|']
    for p,d in by_x:
        r=cells[p,d]
        head.append(f"| {p} × {d} | {float(r['ttft90']):.4f} | {float(r['p99_ms']):.3f} | {float(r['p_hit_pct']):.2f}% | {float(r['d_hit_pct']):.2f}% | {int(r['kv_max']):,} |")
    head+=['','![各组合的两项尾延迟和显存约束](pareto.png)','',
           '## 固定 Prefill 为 Cache，比较 Decode', '',
           '| Decode | D 复用率 | 平均 KV 传输（ms/请求） | D 准入等待 P95（ms） | 首个 Decode 步起的 P99（ms/token） | TPOT P99（ms/token） | 超限次数 |',
           '|---|---:|---:|---:|---:|---:|']
    for d in D:
        r=cells['Cache',d]
        head.append(f"| {d} | {float(r['d_hit_pct']):.2f}% | {float(r['transfer_mean_ms']):.2f} | {float(r['wait_ms']):.2f} | {float(r['pure99']):.2f} | {float(r['p99_ms']):,.2f} | {r['kv_over']}/10 |")
    a,b=cells['Cache','Dynamic'],cells['Cache','Cache']
    pairs=sum(float(runs['Cache','Cache',s]['p99_ms'])<float(runs['Cache','Dynamic',s]['p99_ms']) for s in range(7,98,10))
    drop=100*(1-float(b['p99_ms'])/float(a['p99_ms']))
    transfer=100*(1-float(b['transfer_mean_ms'])/float(a['transfer_mean_ms']))
    head+=['',f'固定 P 为 Cache，D 从 Dynamic 换为 Cache 后，平均 KV 传输时间下降 {transfer:.2f}%，TPOT P99 下降 {drop:.2f}%，在 {pairs}/10 个配对种子中更低。传输耗时按 D 本地未命中的输入 token 数计算。切换策略也改变准入等待、批大小和后续调度，不能把 TPOT 的全部变化归因于传输。','',
           'Decode 为 Isolated 或 Batch 的 16 组出现明显积压，Prefill 排队 P90 为 125.74–484.98 秒。只有 Isolated 列出现 GPU KV 超限。延迟图中超过色标上界的值使用最浅色，格内仍显示各自的实际模拟值。复用率图标出的最大值不表示延迟最优。','',
           '![W3 延迟矩阵](paper-matrices/w3-plusB-latency.png)','',
           '![W3 前缀复用矩阵](paper-matrices/w3-plusB-reuse.png)','',
           '橙色标出十个种子均未超限的组合中该项最优的均值。† 表示至少一个种子的活跃与预留 KV 峰值超过 GPU 容量。矩阵保留相应模拟数值。显存可行性与能否跟上到达速率是两个问题。','',
           '## 数据与口径','',
           '- **请求来源**　Qwen-Plus B 的 10 分钟窗口，包含两路文本日志。前 120 秒的 503 条只预热，后 480 秒的 2,696 条计分。计分输入 P50 为 9,870，P90 为 51,661，最大 72,708 token。输出 P50 为 155，P90 为 725，最大 8,203 token。仅使用有效记录。两路日志中有一路归档不完整，统计只覆盖保留下来的文本请求。仅 139 条计分请求有 Sticky 键。',
           '- **原始线上计数**　计分请求中 1,698 条有缓存命中，占 62.98%。累计命中 45,479,925 / 55,374,098 个输入 token，比例为 82.13%。线上计数只用于描述来源。模拟保留按工具定义与消息内容重建的跨请求共享前缀，按输入长度估计块边界，映射到 16 token 页。日志未提供引擎逐页命中轨迹。P 和 D 的模拟复用率各自从本地缓存状态计算，两个百分比不能相加。',
           '- **回放压力**　沿用该窗口历史主档 35%。将相对到达时刻和两个阶段时长除以 0.35，原始长度、顺序、前缀和计分请求不变。平均 1.966 请求/秒，原时钟的 10 分钟对应约 28.57 分钟模拟时间，再跟踪到请求完成。缓存 TTL 和调度时钟保持不变。',
           '- **硬件与调度**　Qwen3-235B-A22B BF16，12 个引擎共模拟 96 张 A100 80GB。用实测拟合的 Frontier 逐步预测，P 用 eager，每步最多 4 条 Prefill、8,192 个 token，PD 使用全候选和 4,096 token 长度预算块。D 用 CUDA Graph。每个引擎有 32 个槽位，GPU KV 水位 322,816 token，另有 1 TiB 逻辑主存缓存。D 传输带宽每引擎 200 Gbit/s，交接队列阈值 16。未对整步耗时插值，未额外估计主存换页时间。这里是模拟结果，尚未做 96 卡端到端实测。',
           '- **指标**　每次先用最近秩法取分位数，再对十次回放等权平均。TTFT 从到达到首 token。TPOT 在 2,678 条多输出请求上计算，从首 token 到末 token 的总时长除以（输出长度 − 1），包含 D 等待、传输和执行。计算阶段从首个 Decode 步启动算起，包含逐步调度开销。P 复用率按全部计分输入 token 计算，D 只统计进入 Decode 的请求。不同阶段的分位数不能直接相加。',
           '- **约束**　峰值取单引擎在预热、计分、排空全程的活跃与预留页，跨十个种子取最大值。水位只在准入前检查。未超过水位不保证线上没有抢占。结果描述这个固定窗口的调度变化，十个种子不代表十份独立业务样本。']
    for metric,desc,digits in [('ttft90','TTFT P90（秒）',3),('p99_ms','TPOT P99（ms/token）',2),
                              ('p_hit_pct','P 输入 token 复用率（%）',2),('d_hit_pct','D 输入 token 复用率（%）',2),
                              ('kv_over','GPU KV 超限次数（共十次）',0)]:
        head+=['','## '+desc,'','| P ＼ D | '+' | '.join(D)+' |','|---|'+'---:|'*8]
        for p in P:
            vals=[]
            for d in D:
                r=cells[p,d]
                v=f'{float(r[metric]):,.{digits}f}'
                if metric!='kv_over' and int(r['kv_over']):v+=' †'
                vals.append(v)
            head.append('| '+p+' | '+' | '.join(vals)+' |')
    (ROOT/'report.md').write_text('\n'.join(head)+'\n')
    print('Frontier:',by_x,'Feasible:',len(eligible),'Paired wins:',pairs)
if __name__=='__main__':
    main()

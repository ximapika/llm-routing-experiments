"""Create the W3 topology comparison using the checkpointed 640 + 640 measurements."""
from comparison import HERE, D, P, front, pair_data, export, LIMIT, delta_pct

def fmt(r,metric):
    digits={'ttft90':3,'mean_wait':3,'kv_max':0,'kv_over':0,'d_max':0}.get(metric,2)
    return f"{r[metric]:,.{digits}f}"

def main():
    old,cur,contrast=pair_data()
    export(contrast)
    cc='Cache','Cache'
    a,b,c=old[cc],cur[cc],contrast[cc]
    ok={k:v for k,v in cur.items() if not v['kv_over']}
    before=sum(not r['kv_over'] for r in old.values())
    min_tt=min(r['ttft90'] for r in ok.values())
    low=min((k for k,r in ok.items() if r['ttft90']==min_tt), key=lambda k:ok[k]['p99_ms'])
    l=cur[low]
    best=min(v['p99_ms'] for v in ok.values())
    bkeys=[k for k,v in ok.items() if v['p99_ms']==best]
    gains=[100*(1-cur[p,'Cache']['p99_ms']/cur[p,'Dynamic']['p99_ms']) for p in P]
    assert all(cur[p,'Cache']['p99_ms']==min(cur[p,d]['p99_ms'] for d in D) for p in P)
    assert abs(b['d_wait_share']*26780-2)<1e-8 and b['d_wait99']==0 and a['d_wait99']==0
    assert {k for k,r in cur.items() if r['kv_over']}=={(p,'Isolated') for p in P}|{('PD','Sticky')}
    assert cur['PD','Sticky']['kv_over']==1
    assert sum(v['ttft90']==min_tt for v in ok.values())==6
    text=['# W3 · 7P + 5D 和 6P + 6D 的对照','',
          '在同一份 Qwen-Plus B 输入上，将一个 TP8 引擎从 Decode 池移至 Prefill 池。两组都模拟 96 张 A100，按原速 35% 回放。每组 64 个策略组合，每个组合 10 个配对种子。策略名称按 Prefill × Decode 排列。',
          '','[压力对比图](pressure.png) · [尾延迟矩阵](paper-matrices/w3-plusB-7p5d-latency.png) · [KV 复用矩阵](paper-matrices/w3-plusB-7p5d-reuse.png) · [延迟散点图](pareto.png) · [逐组合对照](comparison.csv) · [7P + 5D 汇总](summary.csv) · [完整矩阵](matrices.csv) · [逐种子](runs.csv) · [复核方法](plot-notes.md)','',
          '**7P + 5D 提高了单台 Decode 的压力，但 Cache × Cache 仍很少排队。** 10 次回放累计 26,780 个需要 Decode 的请求实例，仅 2 个在 D 准入前等待。首字 P90 缩短约 200 ms，TPOT P99 增加约 0.77 ms/token。若目标是降低首字延迟，这组分配值得保留。若要观察高并发 Decode 排队，这个窗口的压力仍有限。','',
          f"逐行固定 Prefill，7P + 5D 下的 Decode Cache 仍在 8 行中取得最低 TPOT P99，较 Dynamic 降低 {min(gains):.2f}%–{max(gains):.2f}%。Fixed 与 Dynamic 在本设置下重合。Cache × Cache 的 GPU KV 峰值距水位仅剩 {LIMIT-int(b['kv_max']):,} token，不能按槽位空闲比例推断显存余量。",'',
          '## 固定 Cache × Cache','',
          '| 指标 | 6P + 6D | 7P + 5D | 变化 |','|---|---:|---:|---:|']
    for m,label in [('bs','平均 Decode 批大小'),('slot_pct','Decode 槽位占用率（%）'),('delay_pct','D 准入发生等待的请求（%）'),
                    ('mean_wait','D 准入平均等待（ms/请求）'),('d_wait99','D 准入等待 P99（ms）'),('transfer_mean_ms','平均 KV 传输（ms/请求）'),
                    ('p_hit_pct','P 复用率（%）'),('d_hit_pct','D 复用率（%）'),('ttft90','TTFT P90（秒）'),
                    ('p99_ms','TPOT P99（ms/token）'),('pure99','自首个 D 步起的 P99（ms/token）'),
                    ('kv_max','GPU 活跃及预留 KV 峰值（token）'),('kv_over','超限次数（共 10 次）')]:
        if m.endswith('pct'):
            delta=f"{b[m]-a[m]:+.3f} 个百分点"
        elif m in ('kv_over','mean_wait','d_wait99') or not a[m]:
            delta=f"{b[m]-a[m]:+.0f} 次" if m=='kv_over' else f"{b[m]-a[m]:+.3f} ms"
        else:delta=f"{delta_pct(a[m],b[m]):+.2f}%"
        if b[m]==a[m]:delta='持平'
        places=4 if m=='delay_pct' else None
        v=[fmt(r,m) if places is None else f'{r[m]:.4f}' for r in (a,b)]
        text.append(f'| {label} | {v[0]} | {v[1]} | {delta} |')
    text+=['',f"同种子对比，7P + 5D 有 {10-c['bs_lower']-c['bs_equal']}/10 次平均 Decode 批大小更高，{c['ttft90_lower']}/10 次 TTFT P90 更低，{c['p99_ms_lower']}/10 次 TPOT P99 更低。峰值取每台引擎在预热、计分和排空期间的最大值，再对十个种子取最大值。",'',
           '## 固定 Prefill 为 Cache','',
           '![两种分配下的 Decode 压力](pressure.png)','',
           '表中箭头左侧为 6P + 6D，右侧为 7P + 5D。每个指标分开统计。','',
           '| Decode | 平均批大小 | 槽位占用率（%） | D 平均等待（ms） | TTFT P90（秒） | TPOT P99（ms/token） | 超限次数 |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for d in D:
        u,v=old['Cache',d],cur['Cache',d]
        row=[f"{fmt(u,m)} → {fmt(v,m)}" for m in ('bs','slot_pct','mean_wait','ttft90','p99_ms','kv_over')]
        text.append(f"| {d} | "+' | '.join(row)+' |')
    text+=['','## 显存约束下的延迟','',
           f"按十次均未超过 GPU KV 水位的条件筛选，6P + 6D 有 {before}/64 组，7P + 5D 有 {len(ok)}/64 组。7P + 5D 下，Decode 为 Isolated 的 8 组及 PD × Sticky（1/10 次）均有超限。6 组并列 TTFT P90 最低，其中 TPOT P99 最低的是 **{' × '.join(low)}**（{min_tt:.3f} 秒，{l['p99_ms']:.2f} ms/token）。单看 TPOT P99，最低为 **{best:.2f} ms/token**，对应 {'、'.join(' × '.join(x) for x in bkeys)}。",
           '', '![两种引擎分配下的尾延迟](pareto.png)','',
           '各自分配下未超限的帕累托前沿如下。图中的连线只帮助辨认策略点。策略坐标重复时，表格保留所有名称。','',
           '| 分配 | Prefill × Decode | TTFT P90（秒） | TPOT P99（ms/token） | D 复用率 | KV 峰值（token） |','|---|---|---:|---:|---:|---:|']
    for mode,cells in [('6P + 6D',old),('7P + 5D',cur)]:
        for k in front(cells):
            r=cells[k]
            text.append(f"| {mode} | {' × '.join(k)} | {r['ttft90']:.4f} | {r['p99_ms']:.3f} | {r['d_hit_pct']:.2f}% | {r['kv_max']:,.0f} |")
    text+=['','## 7P + 5D 全矩阵','',
           '![7P + 5D 两项尾延迟](paper-matrices/w3-plusB-7p5d-latency.png)','',
           '![7P + 5D 两侧 KV 复用率](paper-matrices/w3-plusB-7p5d-reuse.png)','',
           '橙色表示十次都未出现显存超限的组合中该指标的最优均值。† 表示至少一次活跃与预留 KV 峰值超过 322,816 token。超限格保留原始模拟值并从排名中排除。高于色条上界的延迟使用最浅色。','',
           '## 设置与限制','',
           '- **输入**　Qwen-Plus B 的 10 分钟文本请求窗口。原 120 秒预热 503 条，之后 480 秒计分 2,696 条，其中 2,678 条有后续输出。保留顺序、长度、按真实消息重建的共享前缀及原调度抽签。间隔和窗口时长除以 0.35。原日志两路中有一路不完整，前缀页边界按输入长度估算。',
           '- **配置**　Qwen3-235B-A22B BF16，12 个 TP8 引擎。根据 A100 80GB 实测拟合 Frontier，逐步原生预测。每步最多 4 条 Prefill，共享 8,192 token 预算。PD 使用全候选。Decode 使用 CUDA Graph。单引擎 32 槽，GPU KV 水位 322,816 token，另有 1 TiB 逻辑主存。D 侧单引擎 KV 传输带宽 200 Gbit/s，交接队列反压阈值为 16。未计算额外主存换页延迟。该实验使用 CPU 模拟。',
           '- **负载**　计分阶段合计生成 836,331 个首字后的 token，输入给 D 的平均需求约 609.82 token/s。按引擎均摊从 101.64 升到 121.96 token/s。D 总槽位从 192 降至 160，总传输带宽从 1,200 降至 1,000 Gbit/s。池内可选择的引擎数和缓存容量也随之变化，不能把差异全部归因于算力。',
           '- **口径**　平均批大小按计分期内启动的 Decode 步计算。槽位占用率按时间加权，含已准入并等待 KV 传输的请求。两者都不能直接当作 GPU 利用率。D 等待从首字产生算到 D 准入。TPOT 包含首字后准入等待、交接与执行。每次回放分别计算最近秩分位数，再取十个种子的均值。']
    (HERE/'report.md').write_text('\n'.join(text)+'\n')
if __name__=='__main__':main()

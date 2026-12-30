"""Build the W3 sampling report from per-run, per-sample and aggregate results."""
from analyze import ROOT, read_audit, rows, P, D, SAMPLES, SEEDS, SPLITS, LIMIT, fmean, baselines, product
a=read_audit()
g={(r['np'],r['P'],r['D']):r for r in rows(ROOT/'summary.csv')}
old=baselines()
by={(r['np'],r['P'],r['D'],r['sample']):r for r in rows(ROOT/'by_sample.csv')}
rr={(r['np'],r['P'],r['D'],r['sample'],r['seed']):r for r in rows(ROOT/'runs.csv')}
c={i:g[i,'Cache','Cache'] for i,_ in SPLITS}
cmp=next(r for r in rows(ROOT/'comparison.csv') if r['P']==r['D']=='Cache')
out=[]
def line(s=''):out.extend((s,''))
def table(head,body):
    out.extend(('| '+' | '.join(head)+' |','|---|'+'---:|'*(len(head)-1)))
    for row in body:out.append('| '+' | '.join(map(str,row))+' |')
    out.append('')
def pct(x,y):return 100*(x/y-1)
def interval(v,n=2):return f'{min(v):,.{n}f}–{max(v):,.{n}f}'
def mean(k,m='samples'):return fmean(r[k] for r in a[m])
def num(r,k,n):return f'{r[k]:,.{n}f}'
def cc(r):return [num(r,k,n) for k,n in metrics]
def topology(i):return f'{i}P + {12-i}D'
def over(r):return f"{int(r['kv_over'])}/{int(r['seeds'])}"
def marker(r):return ' †' if r['kv_over'] else ''
line('# W3 共享前缀抽样 · Qwen-Plus B')
line('**按 35% 抽取请求，按原始时钟回放。** 对同一批请求比较 6P + 6D 和 7P + 5D。每种分配用 96 张模拟 A100，策略名按 Prefill × Decode 排列。每个格子包含 10 份样本 × 10 个调度种子，两种分配共 12,800 次回放。')
line('[抽样检查](sampling.png) · [6P + 6D 延迟](w3-6p6d-latency.png) · [7P + 5D 延迟](w3-7p5d-latency.png) · [散点图](pareto.png) · [汇总](summary.csv) · [分样本](by_sample.csv) · [分次](runs.csv) · [配对比较](comparison.csv) · [数值矩阵](matrices.csv) · [复核说明](REPRODUCE.md)')
line('## 主要结果')
line(f"""固定 Cache × Cache，将一个 Decode 引擎调给 Prefill 后，平均 Decode 批大小由 {c[6]['bs']:.2f} 增至 {c[7]['bs']:.2f}。TTFT P90 由 {c[6]['ttft90']:.3f} 秒变为 {c[7]['ttft90']:.3f} 秒（{pct(c[7]['ttft90'],c[6]['ttft90']):+.2f}%），TPOT P99 由 {c[6]['p99_ms']:.2f} 变为 {c[7]['p99_ms']:.2f} ms/token（{pct(c[7]['p99_ms'],c[6]['p99_ms']):+.2f}%）。按样本先平均调度种子，7P + 5D 有 {int(cmp['ttft90_lower_samples_7p'])}/10 份样本的首字更快，{int(cmp['p99_ms_lower_samples_7p'])}/10 份的 TPOT P99 更低。""")
line('**Cache × Cache 在两种分配下都处于帕累托前沿，200 次回放均未超限。** 固定 Prefill 后，Decode 选 Cache 在两种分配各 8 行的 TPOT P99 都最低。7P + 5D 将批大小提高约 20%，D 槽位占用率仍只有 9.20%，发生准入等待的请求比例低于 0.2%。在这一负载下，主要可观察到 KV 复用和传输差异，持续拥塞仍不明显。')
metrics=[('ttft90',3),('p99_ms',2),('p_hit_pct',2),('d_hit_pct',2),('transfer_mean_ms',2),('bs',2),('slot_pct',2),('kv_max',0)]
table(['Cache × Cache','TTFT P90（s）','TPOT P99（ms/token）','P 复用率（%）','D 复用率（%）','平均传输（ms）','D 批大小','D 槽占用（%）','KV 峰值','超限次数'],
      ([topology(i)+' · '+label,*cc(r),over(r)] for i,j in SPLITS for label,r in [('抽样',c[i]),('降速',old[i,'Cache','Cache'])]))
line('相对全量降速版，按前缀抽样后两种分配的 Cache × Cache 复用率变化均不足 0.6 个百分点。7P + 5D 相对 6P + 6D 的首字延迟降幅从 13.34% 缩小到 4.62%，TPOT P99 增幅从 1.91% 扩大到 3.95%。')
line('旧版将 3,199 条请求的相对到达时间及两个阶段的时长都除以 0.35，窗口延长至 28.57 分钟。新版只回放选中的请求，窗口保持 10 分钟。两者计分到达率分别为 1.9658 和 1.9667 请求/秒。请求集合、局部突发和缓存驻留时间随之变化。对比引擎分配使用相同样本与调度种子，抽样与降速之间仅比较均值。')
line('### Cache × Cache 的样本波动')
table(['样本','可复用比例（%）','6P TTFT P90（s）','7P TTFT P90（s）','6D TPOT P99（ms/token）','5D TPOT P99（ms/token）','6P+6D 超限','7P+5D 超限'],
    ([i,num(a['samples'][i],'potential_pct',2),*(num(by[np,'Cache','Cache',i],k,n) for k,n in [('ttft90',3),('p99_ms',2)] for np,nd in SPLITS),
       *(over(by[np,'Cache','Cache',i]) for np,nd in SPLITS)] for i in SAMPLES))
line('各行分别对 10 个调度种子求平均。样本来自同一窗口，允许相互重叠。每格的 100 次运行不能视为 100 份独立业务流量。')
line('![两种引擎分配的尾延迟](pareto.png)')
line('## 抽样如何保护共享前缀')
line('Qwen-Plus B 的 10 分钟窗口包含两路文本日志，其中一路归档不完整。原窗口有 503 条预热、2,696 条计分，线上记录的输入 token 复用率为 82.13%。工具定义和消息内容用于重建共享前缀，按输入长度估算边界并映射至 16 token 页。日志未记录真实的逐页命中轨迹。线上命中数不参与选样或模拟。')
line('从完整窗口同时处理预热和计分请求。1,364 条请求共享一个 4,096 token 前缀，超过单份样本的 1,120 条配额。抽样器由 256 token 起按共同前缀分组，仅对超过 64 条的组继续细分，候选深度见 sampling.json。短于首层的请求独立抽取。最终 1,643 组中有 198 个多请求组，覆盖 1,754 条请求，最大 60 条，39 组跨越预热边界。保证完整保留或舍弃的是最终分组，共享较浅前缀的不同子组可能分别入选。')
line('每个抽样种子按组生成 128 种确定性排列，按容量整组装入 176 条预热和 944 条计分配额。只根据逐分钟请求数、计分输入与 Decode token 数、预热 token 数偏差选择候选。原请求时间、长度、页号、Sticky 信息与调度抽签保持不变，未入选的请求不预热缓存。逐请求对照使用同样配额、种子和流量匹配规则，仅用于抽样检查。')
header=['计分统计','原窗口','分组抽样均值','逐请求抽样均值','分组抽样范围']
body=[]
for k,title,n in [('n','计分请求',0),('n_d','需要 Decode 的请求',1),('scored_input','输入 token',0),('d_tokens','Decode token',0),('short_n','输入 ≤ 2,048',1),('long_n','输入 ≥ 32,768',1),('sticky_keys','带 Sticky 键',1),('split_groups','被拆开的多请求组',1),('potential_pct','可复用输入比例（%）',2)]:
    body.append([title,num(a['source'],k,n) if k!='split_groups' else '0',f'{mean(k):,.{n}f}',f'{mean(k,"controls"):,.{n}f}',interval([r[k] for r in a['samples']],n)])
table(header,body)
line(f"""**前缀可复用比例**按到达顺序查找此前请求已出现的最长完整页前缀，当前请求至少保留一个新 token。预热也可贡献历史页。假设所有请求共用一份无限容量、即时写入的缓存，不计路由和执行时间。整组抽样比逐条抽样提高 {mean('potential_pct')-mean('potential_pct','controls'):.2f} 个百分点。下图左侧黑线为原窗口估计，右侧黑线为使用全量请求、按 0.35× 降速的模拟复用率。右侧每个点是一个样本的十个调度种子均值。""")
line('![前缀保护和引擎复用](sampling.png)')
line('## 配置与指标')
line('在 CPU 上运行 A100 原生 Frontier 逐步模拟。模型为 Qwen3-235B-A22B BF16，每引擎 TP8、80 GB/卡，P 使用 eager，每步最多 4 条 Prefill 和 8,192 token，PD 使用全候选和 4,096 token 预算块，D 使用 CUDA Graph。每引擎 32 个槽位、322,816 token 的 GPU KV 水位和 1 TiB 逻辑主存缓存。每个 D 引擎的传输带宽为 200 Gbit/s，交接队列阈值为 16。保留相同形状的预测复用，未插值整步耗时，未额外模拟主存换页时间。原生预测一致性检查不能替代 96 卡集群实测。')
line('前 120 秒仅预热，后 480 秒按到达时刻计分，继续模拟至排空。TTFT 从到达到首 token。TPOT 为首末 token 间隔除以（输出 token 数 − 1），含 D 等待、传输和执行，仅计输出至少 2 个 token 的请求。每次回放取最近秩分位数，再对 100 次结果等权平均。P 和 D 复用率的分母分别是全部计分输入 token、需要 Decode 的计分输入 token。')
line('† 表示至少一次回放中某个引擎的活跃和预留 KV 峰值超过水位，检查覆盖预热、计分和排空。容量检查发生在准入前，未超限也无法保证线上不抢占。矩阵橙色标出全部 64 格的最优均值，散点图的帕累托前沿仅考虑从未超限的组合。色阶饱和的格子仍显示原始模拟值。Fixed 和 Dynamic 在本次配置下逐次相同。')
pp=('PD','Dynamic','Fixed','Length','Cache','Sticky','Isolated','Batch')
dd=('Length','Cache','Dynamic','Fixed','TPS','Sticky','Isolated','Batch')
for i,j in SPLITS:
    name=topology(i)
    subset=[r for r in g.values() if r['np']==i]
    feasible=[r for r in subset if not r['kv_over']]
    line(f'## {name}')
    def winners(k,n):
        best=min(r[k] for r in feasible)
        win=[r for r in feasible if r[k]==best]
        return '、'.join(f"{r['P']} × {r['D']}" for r in win)+f'（{best:.{n}f}）'
    win_count=sum(g[i,p,'Cache']['p99_ms']==min(g[i,p,d]['p99_ms'] for d in D) for p in P)
    delta=[-pct(g[i,p,'Cache']['p99_ms'],g[i,p,'Dynamic']['p99_ms']) for p in P]
    line(f'共有 {len(feasible)}/64 组从未超过 GPU KV 水位。限于这些组合，TTFT P90 最低的是 {winners("ttft90",3)}，TPOT P99 最低的是 {winners("p99_ms",2)}。')
    dv=g[i,'Cache','Dynamic']
    wins=sum(rr[i,'Cache','Cache',s,t]['p99_ms']<rr[i,'Cache','Dynamic',s,t]['p99_ms'] for s,t in product(SAMPLES,SEEDS))
    line(f"""逐行固定 Prefill，Decode 选 Cache 在 {win_count}/8 行的 TPOT P99 最低，相对 Dynamic 的降幅为 {interval(delta)}%。Prefill 也用 Cache 时，平均传输耗时从 {dv['transfer_mean_ms']:.2f} 降至 {c[i]['transfer_mean_ms']:.2f} ms，TPOT P99 从 {dv['p99_ms']:.2f} 降至 {c[i]['p99_ms']:.2f} ms/token，配对的 100 次中有 {wins} 次降低。Cache × Cache 的 D 准入等待占 {c[i]['delay_pct']:.4f}%，平均每条等待 {c[i]['mean_wait']:.3f} ms，GPU KV 超限 {over(c[i])} 次。""")
    line(f'[单图 TTFT P90](w3-{i}p{j}d-ttft-p90.png) · [单图 TPOT P99](w3-{i}p{j}d-tpot-p99.png) · [延迟 PDF](w3-{i}p{j}d-latency.pdf) · [复用率 PDF](w3-{i}p{j}d-reuse.pdf)')
    line(f'![{name} 延迟](w3-{i}p{j}d-latency.png)')
    line(f'![{name} 复用率](w3-{i}p{j}d-reuse.png)')
    for k,title,n in [('ttft90','TTFT P90（s）',3),('p99_ms','TPOT P99（ms/token）',2),('p_hit_pct','P 输入 token 复用率（%）',2),('d_hit_pct','D 输入 token 复用率（%）',2),('bs','Decode 平均批大小',2),('mean_wait','D 平均准入等待（ms/请求）',3),('kv_over','GPU KV 超限次数（每组 100 次）',0)]:
        line('### '+title)
        table(['P ＼ D',*dd],([p,*(num(g[i,p,d],k,n)+(marker(g[i,p,d]) if k!='kv_over' else '') for d in dd)] for p in pp))
(ROOT/'report.md').write_text('\n'.join(out),encoding='utf-8')

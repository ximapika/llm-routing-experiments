"""Regenerate the W3 5P + 3D report from the verified 36% results."""
from analyze import ROOT, rows, write, P, D, SAMPLES, LIMIT, product, csv

pp=('PD','Dynamic','Fixed','Length','Cache','Sticky','Isolated','Batch')
dd=('Length','Cache','Dynamic','Fixed','TPS','Sticky','Isolated','Batch')
assert set(pp)==set(P) and set(dd)==set(D)
g={(r['P'],r['D']):r for r in rows(ROOT/'summary.csv')}
assert set(g)==set(product(P,D))
clean={k:r for k,r in g.items() if not r['kv_over']}
sub={(r['P'],r['D'],int(r['sample'])):r for r in rows(ROOT/'by_sample.csv')}
with (ROOT/'paired.csv').open(encoding='utf-8-sig') as f:
    pairs={(r['P'],r['D'],r['ref_P'],r['ref_D']):r for r in csv.DictReader(f)}
out=[]
def paragraph(s):out.extend((s,''))
def table(header,body):
    out.extend(('| '+' | '.join(header)+' |','|---|'+'---:|'*(len(header)-1)))
    for row in body:
        assert len(row)==len(header)
        out.append('| '+' | '.join(map(str,row))+' |')
    out.append('')
def num(r,k,n=2):return f'{r[k]:,.{n}f}'
def flag(r):return '†' if r['kv_over'] else ''
def best(data,k):
    m=min(r[k] for r in data.values())
    return [x for x in data if data[x][k]==m]
def name(x):return ' × '.join(x)
def top(data,k):return '、'.join(map(name,best(data,k)))
def is_front(x):
    r=g[x]
    return x in clean and not any(q['ttft90']<=r['ttft90'] and q['p99_ms']<=r['p99_ms']
            and (q['ttft90']<r['ttft90'] or q['p99_ms']<r['p99_ms']) for q in clean.values())
def rank(x,k):
    if x not in clean:return ''
    return 1+sum(r[k]<g[x][k] for r in clean.values())
def rank_data():
    for x,r in sorted(g.items(),key=lambda item:(item[1]['kv_over']>0,item[1]['p99_ms'],item[1]['ttft90'])):
        yield dict(P=x[0],D=x[1],feasible=int(not r['kv_over']),pareto=int(is_front(x)),
          p99_rank=rank(x,'p99_ms'),ttft90_rank=rank(x,'ttft90'),
          **{k:r[k] for k in ('p99_ms','tpot_ms','ttft90','mean_wait','bs','d_hit_pct','kv_max','kv_over','queue16_runs','joint_pct')})
write('rank.csv',rank_data())
front=sorted([x for x in clean if is_front(x)],key=lambda x:g[x]['ttft90'])
a=g['Cache','Dynamic']
b=g['Cache','Cache']
c=g['Cache','Length']
pd=g['PD','Dynamic']
q=pairs['Cache','Dynamic','Cache','Cache']
paragraph('# W3 · 5P + 3D · 36% 共享前缀抽样 · Decode Length 32K、0% 扩展')
paragraph('模拟 64 张 A100 80 GB，5 个 Prefill 引擎、3 个 Decode 引擎，每个引擎 TP8。完整重跑 8 × 8 组策略，每组 10 份样本 × 10 个调度种子，共 6,400 次。本次只改变 Decode Length 列。其余 7 列全部 5,600 次回放与默认矩阵逐项一致。Cache 与 PD 两行的 Length 列也与参数扫描的 200 次回放逐项一致。')
paragraph('[延迟矩阵](latency.png) · [TTFT P90](ttft-p90.png) · [TPOT P99](tpot-p99.png) · [尾延迟散点图](pareto.png) · [等待](wait.png) · [复用率](reuse.png) · [排名](rank.csv) · [汇总](summary.csv) · [数值矩阵](matrices.csv) · [配对](paired.csv) · [复核方法](REPRODUCE.md)')
paragraph('**论文版 8 × 9 延迟矩阵**　[矢量 PDF](latency-sigcomm.pdf) · [600 dpi PNG](latency-sigcomm.png) · [LaTeX 图注](latency-sigcomm.tex) · [72 组数据](latency-sigcomm.csv) · [方法与对照](SIGCOMM.md)')
paragraph('论文版增加 DenseBalanced 作为第九种 Decode 策略。固定 Cache 做 Prefill，TTFT P90 保持 1.793 秒，TPOT P99 从 Dynamic 的 56.71 降至 45.30 ms/token，降幅为 20.12%。在所有未超限组合中，Dynamic 或 Fixed 做 Prefill、DenseBalanced 做 Decode 的 TPOT P99 最低，为 44.87 ms/token。下文的 8 × 8 表格和排名仍使用原版策略集。')
paragraph('## 原版 8 × 8 主要结果')
paragraph(f"**{len(clean)}/64 个组合的 100 次回放全部未超出 GPU KV 水位。** 其中，TTFT P90 最低的是 {top(clean,'ttft90')}（{min(r['ttft90'] for r in clean.values()):.3f} 秒），TPOT P99 最低的是 {top(clean,'p99_ms')}（{min(r['p99_ms'] for r in clean.values()):.2f} ms/token）。")
paragraph('**Length 参数**　Decode 采用 32,768 token 基准，E 和 F 均为 0%。Prefill 采用原有的 24,576 token 基准，E 和 F 均为 100%。PD 对全部通过负载和预算检查的 P 引擎评分。')
paragraph((ROOT/'discussion.md').read_text().strip())
paragraph('矩阵行是 Prefill 策略，列是 Decode 策略。† 表示至少一次回放中单个引擎的活跃及预留 KV 峰值超过 322,816 token。保留所有原始延迟，主排名和帕累托前沿只考虑 100 次都未超限的组合。Fixed 与 Dynamic 在当前配置下两个阶段的全部逐次结果都相同，因此保留并列。')
paragraph('![全矩阵延迟](latency.png)')
paragraph('## 改动前后的 Decode Length 列')
paragraph('以下各行使用同一批样本和种子。默认配置为 24K、100% 扩展。† 标记按各自配置独立计算。')
with (ROOT/'length_baseline.csv').open(encoding='utf-8-sig') as f:
    before={r['P']:{k:float(v) for k,v in r.items() if k!='P'} for r in csv.DictReader(f)}
def compare_length(p):
    a=before[p]
    b=g[p,'Length']
    delta=(b['p99_ms']/a['p99_ms']-1)*100
    return [p,num(a,'ttft90',3)+flag(a),num(b,'ttft90',3)+flag(b),num(a,'p99_ms')+flag(a),num(b,'p99_ms')+flag(b),f'{delta:+.2f}%',num(b,'mean_wait',2),num(b,'kv_over',0)]
table(['Prefill','原 TTFT P90','新 TTFT P90','原 TPOT P99','新 TPOT P99','TPOT 变化','新 D 等待 ms','新超限次数'],[compare_length(p) for p in pp])
paragraph('TTFT 单位为秒，TPOT 单位为 ms/token。正的变化率表示耗时增加。[逐行配对结果](length_change.csv)')
paragraph('![默认与窄窗口对照](comparison.png)')
paragraph('## 低延迟与显存的权衡')
table(['帕累托前沿','TTFT P90（s）','TPOT P99（ms/token）','D 平均等待（ms）','KV 峰值','剩余 token'],
    ([name(x),num(r,'ttft90',3),num(r,'p99_ms',3),num(r,'mean_wait',3),num(r,'kv_max',0),num(r,'kv_margin',0)] for x in front for r in [g[x]]))
paragraph('![尾延迟散点图](pareto.png)')
paragraph('## 优先比较 Decode 路由')
paragraph(f"""固定 P 为 Cache。Dynamic 相比 Cache，TPOT P99 从 {b['p99_ms']:.2f} 降至 {a['p99_ms']:.2f} ms/token，降低 {float(q['p99_ms_reduction_pct']):.2f}%。按相同样本、相同调度种子配对，Dynamic 在 {q['p99_ms_lower_runs']}/100 次回放中更低。先对各样本内的调度种子求均值，Dynamic 在 {q['p99_ms_lower_samples']}/10 份样本中更低。两者的 TPOT P95 分别为 {a['tpot_ms']:.2f} 和 {b['tpot_ms']:.2f} ms/token，P99 的收益集中在尾部。""")
def detail(r):
    return [r['D']+flag(r),num(r,'ttft90',3),num(r,'tpot_ms'),num(r,'p99_ms'),num(r,'pure99'),num(r,'d_hit_pct'),num(r,'transfer_mean_ms'),num(r,'delay_pct',3),num(r,'mean_wait',3),num(r,'bs'),num(r,'kv_over',0)]
table(['D','TTFT P90（s）','TPOT P95','TPOT P99','纯生成 P99','D 复用率（%）','平均传输（ms）','等待占比（%）','平均等待（ms）','平均 BS','超限次数'],(detail(g['Cache',d]) for d in dd))
paragraph('TPOT 的单位为 ms/token。纯生成从第一次 Decode 步启动算起。等待占比统计在首 token 之后发生过 D 准入等待的多输出请求。等待时间和传输时间均按全部多输出请求计算。')
paragraph('### 样本间的 P99（ms/token）')
table(['样本','Cache × Dynamic','Cache × Length','Cache × Cache','PD × Dynamic'],([i,*[num(r,'p99_ms')+flag(r) for r in [sub['Cache','Dynamic',i],sub['Cache','Length',i],sub['Cache','Cache',i],sub['PD','Dynamic',i]]]] for i in SAMPLES))
paragraph('此表的 † 仅针对这一份样本内的 10 个调度种子。')
paragraph('### 每行的 Decode 最优策略')
def row(p):
    data={d:g[p,d] for d in dd}
    ok={d:r for d,r in data.items() if not r['kv_over']}
    ref=pairs[p,'Dynamic',p,'Cache']
    return [p,'、'.join(d+flag(data[d]) for d in best(data,'p99_ms')),'、'.join(best(ok,'p99_ms')) if ok else '—',len(ok),
        *(num(data[d],'p99_ms')+flag(data[d]) for d in ('Dynamic','Length','Cache')),
        f"{float(ref['p99_ms_reduction_pct']):+.2f}%",ref['p99_ms_lower_samples']+'/10']
table(['P','所有组合最低','未超限最低','未超限列数','Dynamic','Length','Cache','Dynamic 对 Cache 降幅','Dynamic 胜出样本'],(row(p) for p in pp))
paragraph('## 固定 Decode 比较 PD 与 Cache')
def p_compare(d):
    x,y=g['PD',d],g['Cache',d]
    return [d,num(x,'ttft90',3)+flag(x),num(y,'ttft90',3)+flag(y),num(x,'p_wait90',3),num(y,'p_wait90',3),num(x,'p_exec90',3),num(y,'p_exec90',3),num(x,'p_hit_pct'),num(y,'p_hit_pct')]
table(['D','PD 首字','Cache 首字','PD 排队','Cache 排队','PD 执行','Cache 执行','PD 复用（%）','Cache 复用（%）'],(p_compare(d) for d in dd))
paragraph('本表时间均为 P90 秒数。各分位数单独计算，不可相加。')
paragraph('![Decode 平均等待](wait.png)')
paragraph('![P 和 D 的输入 token 复用率](reuse.png)')
paragraph('## 实验口径')
paragraph('Qwen-Plus B 单个 10 分钟窗口，3,199 条请求。跨预热与计分阶段按共享前缀自适应分组，较大的组沿更长前缀细分。以最终分组为抽样单位，198 个多请求组无一被部分选中。每份保留 1,152 条原始请求，前 120 秒 181 条仅预热，后 480 秒 971 条计分，平均 2.023 请求/秒。请求原时刻、长度和调度抽签保持不变，按到达时刻计分并追踪至排空。样本可重叠，种子重复不代表独立流量。一路源日志归档不完整，共享前缀按工具与消息内容重建，按输入长度估计 16 token 页边界。')
paragraph('Qwen3-235B-A22B BF16，A100 80 GB，5P + 3D，每个 TP8 引擎 32 槽、1 TiB 逻辑主存缓存。P 采用 eager 和多请求组批，最多 4 条、8,192 token。PD 给全部合格候选评分，长度预算分块 4,096。D 采用 CUDA Graph，单引擎 KV 交接带宽 200 Gbit/s。D 池总等待队列达到 16 时抑制全新 P 步启动。原生 Frontier 按步预测，未使用整步查表插值。CPU 模拟无法替代 64 卡端到端实测，未单独模拟主存换页时间或超限导致的真实抢占。')
paragraph('TTFT 从到达到首 token。TPOT 为首末 token 的时间差除以（输出 token 数 − 1），包含 D 准入等待、KV 交接与执行。单输出请求不计 TPOT。每轮需要 Decode 的计分请求为 962 至 967 条，先按最近秩取分位数，再等权平均。P 复用率按所有计分输入 token 计算，D 仅用进入 Decode 的计分输入 token。峰值按单引擎活跃和预留页统计，覆盖预热、计分和排空。† 标记保留全部运行，不剔除超限种子。')
paragraph('## 数值矩阵')
for field,title,n in [('ttft90','TTFT P90（s）',3),('p99_ms','TPOT P99（ms/token）',3),('tpot_ms','TPOT P95（ms/token）',2),('mean_wait','Decode 平均等待（ms/请求）',3),('p_hit_pct','Prefill KV 复用率（%）',2),('d_hit_pct','Decode KV 复用率（%）',2),('bs','Decode 平均批大小',2),('e2e_avg_s','单请求平均完成延迟（s）',3),('e2e95_s','单请求完成延迟 P95（s）',3),('e2e99_s','单请求完成延迟 P99（s）',3),('kv_max','GPU KV 峰值（token）',0),('kv_over','GPU KV 超限次数（共 100 次）',0)]:
    paragraph('### '+title)
    def cell(r):
        return num(r,field,n)+(flag(r) if field!='kv_over' else '')
    table(['P ＼ D',*dd],([p,*(cell(g[p,d]) for d in dd)] for p in pp))
(ROOT/'report.md').write_text('\n'.join(out),encoding='utf-8')

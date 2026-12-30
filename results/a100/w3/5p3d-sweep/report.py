"""Report measured policy tradeoffs on matched sample/seed pairs."""
from analysis5 import *
def load_csv(name):
    with (ROOT/name).open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            def numeric(x):
                try:return float(x)
                except ValueError:return x
            yield {k:numeric(v) for k,v in r.items()}
s={(r['pct'],r['P'],r['D']):r for r in load_csv('summary.csv')}
samples={(r['pct'],r['P'],r['D'],r['sample']):r for r in load_csv('by_sample.csv')}
pairs={(r['pct'],r['P'],r['D'],r['ref_P'],r['ref_D']):r for r in load_csv('paired.csv')}
traffic={r['pct']:r for r in load_csv('traffic.csv')}
same={(r['np'],r['P'],r['D']):r for r in load_csv('same35.csv')}
lines=[]
def para(text):lines.extend((text,''))
def table(header,content):
    lines.extend(('| '+' | '.join(header)+' |','|---|'+'---:|'*(len(header)-1)))
    for row in content: lines.append('| '+' | '.join(map(str,row))+' |')
    lines.append('')
def fmt(r,k,n=2):return f'{r[k]:,.{n}f}'
def mark(r,k,n=2):return fmt(r,k,n)+('†' if r['kv_over'] else '')
def vals(r,spec):return [fmt(r,k,n) for k,n in spec]
def flag(r):return f"{int(r['kv_over'])}/{int(r['seeds'])}"
def best(t,p,clean=False):
    g=[s[t,p,d] for d in D if not clean or not s[t,p,d]['kv_over']]
    return min(g,key=lambda x:x['p99_ms'])['D'] if g else '—'
def print_detail(t,p):
    key='p99_ms'
    def row(d):
        r=s[t,p,d]
        return [d,fmt(r,'ttft90',3),fmt(r,'tpot_ms'),mark(r,key),fmt(r,'pure99'),fmt(r,'d_hit_pct'),fmt(r,'transfer_mean_ms'),fmt(r,'delay_pct'),fmt(r,'mean_wait',3),fmt(r,'bs'),fmt(r,'kv_max',0),flag(r)]
    table(['Decode','TTFT P90（s）','TPOT P95','TPOT P99','纯生成 P99','D 复用率（%）','平均传输（ms）','D 等待占比（%）','D 平均等待（ms）','步均 BS','KV 峰值','超限'],(row(d) for d in D))
def print_pairs(t,p):
    rows_=[]
    for d,other in [('Length','Cache'),('Dynamic','Cache'),('Length','Dynamic'),('Cache','TPS'),('Length','Sticky')]:
        r=pairs[t,p,d,p,other]
        rows_.append([d+' 对 '+other,fmt(r,'p99_ms'),fmt(r,'ref_p99_ms'),fmt(r,'p99_ms_reduction_pct')+'%',
                      f"{int(r['p99_ms_lower_runs'])}/100",f"{int(r['p99_ms_lower_samples'])}/10",
                      fmt(r,'p99_ms_min_sample_delta')+' 至 '+fmt(r,'p99_ms_max_sample_delta')])
    table(['Decode 对照','前者 P99','后者 P99','前者降幅','配对胜次','样本胜次','样本平均差值范围'],rows_)
para('# W3 · 5P + 3D 的 Decode 策略与抽样压力')
para('**目标**　固定 Prefill 后比较 Decode 路由对 TPOT P99 的影响。其次，固定 Decode 比较 PD 与 Cache 的 TTFT P90。两种 Prefill 和五种 Decode 共 10 个组合。主扫描覆盖 13 档，观察到排序变化后在 28% 至 39% 之间加测 7 档。共 19,100 次回放。')
para('[Decode 扫描](decode.png) · [低压区细节](decode-detail.png) · [Prefill 扫描](prefill.png) · [同样本对照](same35.csv) · [尾部拆解](tail.png) · [汇总](summary.csv) · [分样本](by_sample.csv) · [配对差值](paired.csv) · [流量](traffic.csv) · [排名](rank.csv) · [矩阵](matrices.csv) · [复核](REPRODUCE.md)')
para('## 主要结果')
para((ROOT/'findings.md').read_text().strip())
para('**读表方法**　所有 TPOT 的单位为 ms/token。† 表示该策略至少一次回放的单引擎活跃与预留 KV 峰值超过 322,816 token。每档表格同时给出所有候选中的最低值和从未超限候选中的最低值。后者没有删除任何运行，只有整组都符合容量条件才参与比较。')
para('![同样本下 Decode Cache 与 Dynamic 随压力变化的差异](paired.png)')
para('每条蓝线连接同一份流量样本上两种 D 策略的结果。分别先取 10 个路由种子的均值。不同抽样比例会重新选取样本，跨面板只比较分布与总体趋势。')
para('![Decode TPOT 变化及显存超限比例](decode.png)')
para('![中低压力区间加测](decode-detail.png)')
for p in ['Cache','PD']:
    para(f'## Prefill 固定为 {p}')
    def line(t):
        return [f'{t}%',fmt(traffic[t],'rps',3),*(mark(s[t,p,d],'p99_ms') for d in D),best(t,p),best(t,p,True)]
    table(['抽样','请求/s',*D,'最低','未超限最低'],(line(t) for t in RATES))
    para('### 固定 35% 抽样，比较 Decode 路由')
    print_detail(35,p)
    print_pairs(35,p)
    para('### 加测 36% 抽样，比较 Decode 路由')
    print_detail(36,p)
    print_pairs(36,p)
    para('配对胜次按相同样本和种子逐次比较。样本胜次在每份样本内先平均 10 个路由种子，再看前者是否更低。差值为前者减后者。')
para('## 35% 下的相同请求与不同配比')
para('三组实验逐份校验了入选请求摘要、时间和调度种子。6P + 6D 与 7P + 5D 各用 96 张模拟 A100，5P + 3D 用 64 张。以下固定 P 为 Cache。')
table(['引擎','D','TTFT P90（s）','TPOT P99','D 步均 BS','D 槽占用率（%）','D 等待（ms）','平均传输（ms）','超限次数'],
      ([f'{np}P + {nd}D',d,fmt(r,'ttft90',3),mark(r,'p99_ms'),fmt(r,'bs'),fmt(r,'slot_pct'),fmt(r,'mean_wait',3),fmt(r,'transfer_mean_ms'),int(r['kv_over'])]
       for np,nd in [(6,6),(7,5),(5,3)] for d in ('Cache','Dynamic','Length') for r in [same[np,'Cache',d]]))
para('![固定 35% 的最慢 1% 请求耗时分解](tail.png)')
para('按每次回放的 TPOT 选出最慢 1% 多输出请求，计算这批请求等待、交接、执行所占的平均时间。三部分之和是尾组的平均 TPOT。P99 是这一组附近的分界值，不能把它与柱高直接比较。')
para('## PD 与 Cache 的首字表现')
para('固定 D 为 Cache。均值的降幅为正代表 PD 更快。P 排队和执行的分位数分别求得，不能直接相加。末两列分别为 Cache 和 PD 回放中，D 等待队列达到背压阈值 16 的次数，以回放为计数单位。')
def pd_line(t):
    a,b=s[t,'Cache','Cache'],s[t,'PD','Cache']
    x=pairs[t,'PD','Cache','Cache','Cache']
    return [f'{t}%',mark(a,'ttft90',3),mark(b,'ttft90',3),fmt(x,'ttft90_reduction_pct')+'%',fmt(a,'p_wait90',3),fmt(b,'p_wait90',3),fmt(a,'p_hit_pct'),fmt(b,'p_hit_pct'),int(a['queue16_runs']),int(b['queue16_runs'])]
table(['抽样','Cache TTFT P90','PD TTFT P90','PD 降幅','Cache 排队 P90','PD 排队 P90','Cache 复用率（%）','PD 复用率（%）','Cache 背压','PD 背压'],(pd_line(t) for t in RATES))
para('![固定 Decode 为 Cache 时的 TTFT 与 P 排队](prefill.png)')
para('[查看 25% 至 40% 的局部比较](prefill-detail.png)')
para('## 数据来源、抽样和归因限制')
para('Qwen-Plus B 两路文本日志，连续观测 10 分钟。前 120 秒仅预热，后 480 秒按到达时刻计分，排空到所有请求完成。原窗口 3,199 条请求，503 条预热、2,696 条计分。一路日志归档不完整。按工具定义和消息内容重建共享前缀，根据输入长度估计边界，映射到 16 token 页。未使用线上命中数决定调度。')
para('保留请求原始时间、长度、前缀和抽签。跨预热与计分一起分组，从 256 token 到 16,384 token 逐层细分超过 64 条的组，最终 1,643 组中有 198 个多请求组，39 个跨阶段。只保证最终分组整组入选或舍弃，较浅的共同前缀可能分属不同组。只由已选请求预热缓存。每个比例、每个抽样种子从 128 个排列按每分钟到达数和输入与输出 token 量的偏差选样，未使用策略表现筛选。每档生成独立的抽样清单，比例之间并非嵌套。35% 的 10 份清单与前次归档逐一相同。')
para('20 档中，19 档各取 10 份样本，每份 10 个路由种子。100% 只有一个完整窗口和 10 个路由种子。样本可重叠。先对每次回放的请求取最近秩分位数，再对回放等权平均。TPOT 包含首 token 后至最后一个 token 的准入等待、交接和执行，分母为输出长度减一，单输出请求不计 TPOT。低比例每次只有数百条输出超过一个 token 的请求，P99 受少数较慢请求影响。')
para('全程在 CPU 上用 Frontier 逐步模拟 A100 80 GB 运行 Qwen3-235B-A22B BF16。每引擎 TP8、32 槽，5P + 3D 共 64 张模拟卡。P 为 eager，每步最多 4 条、8,192 token。PD 按 4,096 token 长度预算评估所有合格引擎。D 使用 CUDA Graph，每引擎 200 Gbit/s。其他参数沿用 W3，包括 1 TiB 逻辑主存缓存和 D 总等待队列背压阈值 16。无整步查表插值。每批核对 175 个单请求与 48 个多请求形状，确保原生预测实现一致。未验证 64 卡端到端真实延迟，未单独模拟主存换页及超限抢占。')
para('本轮按问题聚焦 2 × 5 组合，不覆盖全部 8 × 8 策略。低压力下小于 1 ms/token 的均值差距不宜视为真机上的稳定优势。结果仅适用于该窗口与当前配置。')
(ROOT/'report.md').write_text('\n'.join(lines),encoding='utf-8')

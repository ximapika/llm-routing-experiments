# W1 · 96 张 A100 上的 56 组真机实测

[逐组对照](report.md) · [离线交互表](overview.html) · [完整数据](summary.csv) · [缓存审计](cache_audit.csv) · [Isolated 排队分析](isolation.md) · [运行说明](../../../../real-machine/README.md)

在这次 15 分钟回放中，**Cache × Cache** 的首 token 延迟（TTFT）和每个后续输出 token 的生成时间（TPOT）的 P90 均最低，联合达标率也最高。模拟与实测的 TTFT P90 前五名顺序相同，TPOT P90 前四名顺序相同。

| 指标 | Cache × Cache 实测 / 模拟 | Weighted × Fixed 实测 / 模拟 | 实测变化 |
|---|---:|---:|---:|
| TTFT P90（秒） | 2.047 / 1.889 | 7.094 / 6.126 | −71.15% |
| TPOT P90（毫秒/token） | 34.09 / 40.32 | 116.20 / 107.85 | −70.66% |
| KV 复用率 | 77.90% / 77.76% | 47.19% / 47.02% | +30.71 个百分点 |
| 联合达标率 | 89.10% / 89.67% | 52.47% / 55.40% | +36.63 个百分点 |

## 实测策略矩阵

![两张实测热力图，行是 Traffic layer，列是 Request layer。Cache × Cache 在两个指标上均最优。](w1-p90-matrix.png)

[矩阵 PDF](w1-p90-matrix.pdf) · [LaTeX 图注](w1-p90-matrix.tex)

行代表 Traffic layer，列代表 Request layer。TTFT 使用对数色阶，TPOT 使用线性色阶。按 [W1 可比范围](../../../../metrics/report.py)，仅测试 7 × 8 组。原窗口的 6,057 条请求均缺少 HRW 所需的 `affinity_bucket`，HRW 会回退到 Weighted。Multi、PD、Stage 也不参加本次比较。

## 两项延迟的关系

![56 个实测点。左下角放大图标出五个低延迟组合，Cache × Cache 是唯一的帕累托最优点。](w1-ttft-tpot-p90.png)

[散点图 PDF](w1-ttft-tpot-p90.pdf) · [LaTeX 图注](w1-ttft-tpot-p90.tex) · [56 个点的原始坐标](latency_p90.csv)

主图横轴为对数刻度。放大图两轴均为线性。两图仅使用实测值，图中排名与最优点按未舍入的数值确定。

## 模拟与实测的差异

| 指标 | 策略两两排序一致 | 绝对相对误差中位数 | 误差在 10% 以内 |
|---|---:|---:|---:|
| TTFT P90 | 1,441 / 1,540（93.6%） | 10.8% | 24 / 56 |
| TPOT P90 | 1,450 / 1,540（94.2%） | 4.9% | 40 / 56 |

误差以实测为分母。Balanced × Isolated 的 TTFT P90 实测 221.25 秒，模拟 8.87 秒。两者排队 P90 分别为 220.48 秒和 5.72 秒，预填 P90 分别为 1.68 秒和 1.87 秒。[实测的逐引擎统计](isolation.csv)显示服务 1 的 650 条长请求全部落在同一引擎。模拟没有逐请求落点记录，无法确定首次分歧的原因。

## 回放与计分

- **范围**　按共享前缀分组抽样 80%，取原 20 分钟的最后 15 分钟，保留原始到达间隔。使用[样本 5、调度种子 7 的模拟结果](seed7_all56.csv)配对。样本根据模拟表现选定，每组只计一次完整实测，结果不能用于估计跨样本或跨种子的波动。
- **硬件**　12 台服务器，每台 8 张 A100-SXM4-80GB 运行一个 TP8 引擎。3 个服务，每个服务 4 个引擎。vLLM 0.10.2 负责实际组批。每引擎主机 KV 为 512 GiB，实际 GPU KV 容量为 320,032 token，比模拟预算 322,816 低 0.86%。42 组模拟出现过固定 KV 超预算，均保留在对照中。Cache × Cache 未超预算。
- **计分**　每组 3,585 条请求，预热 120 秒。按计划到达时间选取后 780 秒的 3,137 条请求，跟踪到排空，用最近秩计算分位数。TPOT 排除单 token 输出后计入 3,132 条。联合达标要求 TTFT ≤ 2 秒且 TPOT ≤ 100 毫秒，单 token 请求只检查 TTFT。吞吐按计分期内实际完成量计算。
- **完整性**　56 组共完成 200,760 条请求。Cache × Fixed 和 Weighted × Sticky 各因平台驱逐中断一次，冷启动补跑后仅纳入完整结果。vLLM 在完整回放中共发生 444 次请求抢占，含预热。
- **缓存**　各组排空请求，切换时重建路由状态并清除 GPU 前缀缓存。672 份引擎重置回执全部通过。DRAM 用独立前缀隔离，旧块由 LRU 淘汰，未逐组物理清空。各引擎首请求命中和同窗内找不到来源的复用均为零。

## 数据和复现

[summary.csv](summary.csv) 每行一组，`routing` 和 `engine` 对应图中的两个层级。`sim7_` 是配对模拟值，`error_pct_` 是模拟相对实测的有符号偏差。`requests` 按到达计数，`completed` 按完成时刻计数。两者的差值不能直接解释为未完成请求数。[计分脚本](../../../../real-machine/w1_report.py)和[缓存审计脚本](../../../../real-machine/w1_cache_audit.py)记录完整口径。归档只包含汇总数据，原始请求和集群日志保留在实验环境中。

在本目录用 Python 3.10 和仓库的[绘图依赖](../../../../requirements.txt)复现。先核对归档，再从 CSV 生成离线交互表和两张图。绘图使用 Matplotlib 3.10.9 和 Times New Roman，字体替换可能改变排版。PDF 为 6.99 英寸宽的双栏跨栏图，PNG 为 600 dpi。

```bash
shasum -a 256 -c SHA256SUMS
python3 -B overview.py
python3 -B plot_w1.py
```

将 PDF 和同名 `.tex` 放在论文主文件旁，用 `\input{w1-p90-matrix}` 和 `\input{w1-ttft-tpot-p90}` 插入。[绘图脚本](plot_w1.py)同时输出散点坐标。

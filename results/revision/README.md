# 服务和引擎策略复验

本次用两组原始流量重跑修订后的策略。所有数字来自离散事件模拟。分支保留[原 W1](../w1/report.md) 和[原 W2](../w2/report.md) 的独立快照，表中策略顺序均为服务路由 × 引擎调度。

**主要结论**　[W1](#w1--多轮请求) 的 Cache × Cache 仍有最低的首 token 延迟，KV 复用率比原版低 3.62 个百分点。[W2](#w2--长短输入混合) 的整体第一名随采样周期和 BinPack 优先级变化。讨论策略选择前，建议先确认这两个部署参数以及更看重整体 P90 还是 2 秒达标率。

## 对照设计

| 运行 | 策略 | 两层命中输入 | 服务负载 | 用途 |
|---|---|---|---|---|
| Legacy | 原版 | 驻留可复用量 | 实时 | 核对已有结果 |
| E0 | 修订版 | 驻留可复用量 | 实时 | 观察策略规则合计影响 |
| E1 | 修订版 | 路由前缀索引 | 实时 | 与 E0 比较命中估计 |
| E2 | 修订版 | 驻留可复用量 | 每秒采样 | 与 E0 比较负载采样 |
| **E3** | 修订版 | 路由前缀索引 | 每秒采样 | 两项同时启用 |

固定引擎 Cache 命中权重 20 和服务层命中权重 10。E0 至 E3 都将排队数计入引擎 Cache 的首轮压力和负载评分，BinPack 默认同档按权重选址。引擎负载按生命周期事件更新，附加传输延迟为 0。索引 TTL 为 900 秒，单窗内不会过期。详细规则、近似和可调参数见[模拟器说明](../../simulator/README.md#策略修订和观测模式)。

两组都使用同一套 H200 TP8 Frontier 计时表，每个窗口独立冷启动 600 秒，先预热 120 秒。每个种子先合并两窗计分请求求分位数，再对 10 个配对种子求均值。种子改变调度抽签，流量固定。下文胜负只说明这批请求上的抽签波动。排名均指可比组合中的整体 P90 TTFT，越小越好。散点图按两个坐标计算帕累托前沿。

代码基线为 `7a7c5cf`，修订后的回放内核为 `07992f0`。Legacy 全量重跑的 W1 880 条、W2 800 条策略与种子组合，所有公开指标及 W2 分组值均与原快照逐项相同。E0 至 E3 另跑 6,720 条，补充敏感性实验共 3,260 条。每条包含两个窗口。

## W1 · 多轮请求

**Cache × Cache 的首 token 延迟最低。** 相比 Weighted × Fixed，P90 TTFT 下降 53.2%，P90 TPOT 下降 29.7%，KV 复用率提升 29.61 个百分点。联合 SLO 达标率却低 2.44 个百分点。W1 的两个窗口分别计分 2,413 和 2,420 条请求，3 个服务各 4 个引擎。共 88 种组合，56 种参与排名。联合 SLO 要求 TTFT 不超过 2 秒，且多 token 输出的 TPOT 不超过 100 ms。

| E3 组合 | 原名次 → E3 | TTFT P90 秒 | TPOT P90 ms/token | 联合达标 | KV 复用 |
|---|---:|---:|---:|---:|---:|
| Cache × Cache | 1 → 1 | **1.439** | 131.67 | 4.24% | 76.06% |
| Balanced × Cache | 2 → 2 | 1.474 | 133.01 | 4.07% | 76.81% |
| Pure × Cache | 3 → 3 | 1.599 | 134.64 | 4.25% | 76.40% |
| BinPack × Cache | 23 → 4 | 1.962 | 154.59 | 5.42% | 64.15% |
| BinPack × Length | 37 → 22 | 2.683 | 195.72 | **6.69%** | 46.94% |
| Weighted × Fixed | 29 → 28 | 3.076 | 187.32 | 6.68% | 46.45% |
| Length × Isolated | 49 → 49 | 2,003.838 | **123.25** | 1.85% | **79.65%** |

Cache × Cache 比 Balanced × Cache 平均快 34 ms，10 个种子中有 6 个更快，差值从快 211 ms 到慢 160 ms。单看 TPOT 或 KV 复用率会选到 Length × Isolated，但它有严重的首 token 排队。图中横轴超过 600 秒的点来自计分请求在窗口结束后继续排空。

![W1 首 token 和逐 token P90，橙色为帕累托前沿](w1/e3/w1-ttft-tpot-p90.png)

### W1 中估计命中的影响

| 整体 P90 TTFT 秒 | 原版 | E0 | E1 | E2 | E3 |
|---|---:|---:|---:|---:|---:|
| Cache × Cache | 1.128 | 1.095 | 1.335 | 1.177 | 1.439 |
| Balanced × Cache | 1.186 | 1.164 | 1.474 | 1.166 | 1.474 |
| Pure × Cache | 1.317 | 1.310 | 1.599 | 1.310 | 1.599 |
| BinPack × Cache | 2.549 | 1.911 | 1.952 | 1.921 | 1.962 |
| Length × Dynamic | 36.340 | 36.340 | 118.754 | 37.954 | 114.509 |

- Cache × Cache 从原版至 E0 快了 33 ms。相对 E0，仅切换命中估计增加 241 ms，仅采样负载增加 82 ms，两者同时启用增加 345 ms。路由选择会反馈到后续的缓存与队列，两个效应不能直接相加。
- 相比旧版，E3 下 Cache × Cache 的 10 个种子全部变慢，平均多 311 ms，KV 复用率从 79.68% 降至 76.06%。服务和引擎层预测有命中但实际可复用量为零的比例仅 0.03%、0.06%，命中比例平均绝对误差却有 11.94、17.93 个百分点。主要误差在于能复用多少。服务 prefill 利用率误差为 4.20 个百分点，1.27% 的请求在初始桶以外执行。
- 56 个可比组合中，18 个比旧版更快、5 个持平、33 个更慢，42 个名次变化。BinPack × Cache 的主要改善出现在策略修订阶段。Length × Dynamic 名次不变，P90 却升至 114.509 秒，需单独关注积压。

### W1 前两名对采样的敏感性

固定 Cache 引擎，只复核两种服务路由。表中为整体 P90 TTFT 秒，最后一列按相同种子逐一比较。[补充试验分种子指标](w1/sensitivity.csv)

| 采样周期 | 附加延迟 | Cache × Cache | Balanced × Cache | Cache × Cache 更快 |
|---|---:|---:|---:|---:|
| 500 ms | 0 | 1.414 | 1.447 | 7/10 |
| 1,000 ms | 0 | 1.439 | 1.474 | 6/10 |
| 2,000 ms | 0 | 1.465 | 1.440 | 4/10 |
| 1,000 ms | 100 ms | 1.439 | 1.478 | 6/10 |

[四组对照 CSV](w1/comparison.csv) · [E0](w1/e0/report.md) · [E1](w1/e1/report.md) · [E2](w1/e2/report.md) · [E3 完整矩阵](w1/e3/report.md) · [E3 汇总](w1/e3/summary.csv) · [坐标](w1/e3/latency_p90.csv) · [矢量图](w1/e3/w1-ttft-tpot-p90.pdf)

## W2 · 长短输入混合

**整体和长请求 P90 最低的是 BinPack × Batch。若更在意 2 秒内完成 prefill 的比例，Length × Dynamic 最高。** W2 取相同的 5% 样本，两个窗口分别计分 2,748 和 2,780 条，9 个服务各 2 个引擎。共 80 种组合，36 种参与排名。TTFT 截止到 prefill 完成。短请求至多 2,048 token，长请求至少 32,768 token。

| E3 组合 | 原名次 → E3 | 整体 P90 秒 | 短 P90 秒 | 长 P90 秒 | 2 秒达标 | KV 复用 |
|---|---:|---:|---:|---:|---:|---:|
| BinPack × Batch | 9 → 1 | **9.923** | 4.186 | **12.262** | 44.02% | 6.62% |
| Cache × Length | 7 → 2 | 10.005 | 4.861 | 12.409 | 45.69% | 14.23% |
| BinPack × Dynamic | 11 → 3 | 10.012 | 4.658 | 12.481 | 37.65% | 6.69% |
| Cache × Dynamic | 1 → 4 | 10.026 | 5.115 | 12.380 | 45.88% | 14.24% |
| Length × Dynamic | 4 → 7 | 10.286 | 0.317 | 13.373 | **55.65%** | 14.54% |
| Cache × Cache | 3 → 8 | 10.390 | 5.632 | 12.821 | 45.28% | 15.50% |
| Weighted × Fixed | 30 → 30 | 24.050 | 21.307 | 26.987 | 21.16% | 6.66% |

BinPack × Batch 比 Cache × Dynamic 平均快 103 ms，10 个种子中有 8 个更快。逐种子差值从快 543 ms 到慢 240 ms。它比第二名 Cache × Length 平均快 82 ms，7 个种子更快。比起这几组接近的整体均值，长短请求的差异更大。Length × Dynamic 将短请求 P90 降至 0.317 秒，长请求 P90 相比 BinPack × Batch 增加 1.110 秒。Cache × Isolated 虽然短请求最低，只有 0.175 秒，长请求却达到 249.999 秒。

![W2 的短、长请求 P90，橙色为帕累托前沿](w2/e3/w2-short-long-ttft-p90.png)

### W2 排名为什么会变

| 整体 P90 TTFT 秒 | 原版 | E0 | E1 | E2 | E3 |
|---|---:|---:|---:|---:|---:|
| Cache × Dynamic | 8.836 | 8.836 | 9.005 | 9.879 | 10.026 |
| BinPack × Batch | 10.520 | 9.852 | 9.852 | 9.923 | 9.923 |
| Length × Dynamic | 9.542 | 9.542 | 9.513 | 10.131 | 10.286 |
| Cache × Cache | 9.453 | 9.451 | 9.479 | 10.280 | 10.390 |

- Cache × Dynamic 在 E0 到 E2 增加 1.042 秒，仅改命中估计的 E0 到 E1 增加 0.169 秒。E3 中所选服务的 prefill 利用率平均绝对误差为 7.11 个百分点，排队 P90 从 E0 的 3.526 秒增至 5.116 秒。该组合在这批流量上对负载采样更敏感。
- BinPack × Batch 在 E0 就比旧版快了 0.669 秒。这个组合不读前缀索引，因此 E0 与 E1 相同，E2 与 E3 也相同。E3 的 36 组中，19 组比原版更快，3 组相同，14 组更慢。31 组名次发生变化。
- Cache × Cache 在 E3 中的服务、引擎命中比例平均绝对误差为 2.72、3.51 个百分点。预测有命中、到达时却没有可复用前缀的比例分别为 1.43%、1.64%。另有 1.27% 的计分请求在初始桶以外执行。

### W2 对采样和优先级的敏感性

每次只变更 E3 的一类设置，并重新运行 80 组 × 10 种子。表中为整体 P90 TTFT 秒。[全部可比组合](w2/sensitivity.csv)

| 采样周期 | 附加延迟 | BinPack 优先级 | Cache × Dynamic | BinPack × Batch | 第一名 |
|---|---:|---|---:|---:|---|
| 500 ms | 0 | 同档 | 9.485 | 9.856 | Cache × Dynamic |
| 1,000 ms | 0 | 同档 | 10.026 | 9.923 | BinPack × Batch |
| 2,000 ms | 0 | 同档 | 11.332 | 9.916 | BinPack × Batch |
| 1,000 ms | 100 ms | 同档 | 10.072 | 9.851 | BinPack × Batch |
| 1,000 ms | 0 | 按服务编号递增 | 10.026 | 10.138 | Cache × Length |

上线策略的判断仍需核对实际采样周期和优先级设置。1 秒是本次实验假设。固定样本和抽签种子无法涵盖流量变化或跨机器时延。

[四组对照 CSV](w2/comparison.csv) · [E0](w2/e0/report.md) · [E1](w2/e1/report.md) · [E2](w2/e2/report.md) · [E3 完整矩阵](w2/e3/report.md) · [E3 分长度指标](w2/e3/by_length.csv) · [坐标](w2/e3/latency_p90.csv) · [矢量图](w2/e3/w2-short-long-ttft-p90.pdf)

## 如何复核

`comparison.csv` 保留全部组合。每行是一个模式下某组策略的均值，排名和前沿只对可比策略填写。`delta_legacy_ms` 与 `delta_e0_ms` 是整体 P90 TTFT 相对对应参照的毫秒差，负值表示更快。`faster_than_legacy` 与 `equal_to_legacy` 为逐种子计数。每组目录内的 `metrics.json` 提供分种子汇总，可沿用原有绘图命令。

观测指标合并两个计分窗口和十个种子。服务命中对照到达时所选服务的最佳引擎，引擎命中对照初始桶。命中和负载的 `mae_pp` 是比例的平均绝对误差，单位为百分点。`predicted_pct` 是有命中信号的请求占比，`false_pct` 只在这些请求中统计到达时可复用量为零的比例。最终执行时才计算实际 KV 复用率。`different_engine_pct` 按初始桶与执行引擎不同的请求占比统计，包含重分桶。无相应决策或分母为零时留空。负载误差对全部请求计算，包括不依赖该负载选址的策略。

准备好[本地 trace 和计时表](../../README.md#使用本地-trace)后，在仓库根目录执行。运行器把原始回放留在 `artifacts/`，最后两条命令将筛选后的汇总写到 `artifacts/aggregate/`。

```bash
for w in w1 w2; do
  python -m "$w.run" --mode legacy --output "artifacts/revision/$w/legacy"
  python -m "$w" --mode all --output "artifacts/revision/$w"
done
python -m w1.sensitivity --output artifacts/aggregate/w1/sensitivity.csv
for period in 500 2000; do
  python -m w2.run --mode e3 --report-ms "$period" --output "artifacts/revision/w2/period-$period"
done
python -m w2.run --mode e3 --report-delay-ms 100 --output artifacts/revision/w2/delay-100
python -m w2.run --mode e3 --service-order 0 1 2 3 4 5 6 7 8 --output artifacts/revision/w2/order
python -m metrics.revision w1
python -m metrics.revision w2 --extra period-500 period-2000 delay-100 order
```

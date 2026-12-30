# A100 路由实验

**[W3 · 5P + 3D，36% 抽样完整 8 × 8 矩阵](w3/5p3d-kv36/report.md)**　6,400 次模拟。固定 Prefill 为 Cache，Decode Dynamic 的 TPOT P99 比 Cache 低 24.75%，两组都未超出 GPU KV 水位。[双指标矩阵](w3/5p3d-kv36/latency.png) · [散点图](w3/5p3d-kv36/pareto.png) · [复用率](w3/5p3d-kv36/reuse.png) · [等待时间](w3/5p3d-kv36/wait.png) · [汇总](w3/5p3d-kv36/summary.csv)

**[W3 · 5P + 3D 抽样扫描](w3/5p3d-sweep/report.md)**　固定 Prefill 为 Cache，25% 时 Decode Cache 的 TPOT P99 更低，36% 时 Dynamic 更低，两个比例的两组策略均未超出 GPU KV 水位。覆盖 20 档、10 个策略组合。[样本配对图](w3/5p3d-sweep/paired.png) · [Decode 细节](w3/5p3d-sweep/decode-detail.png) · [Prefill 比较](w3/5p3d-sweep/prefill.png) · [逐组合数据](w3/5p3d-sweep/summary.csv)

**[W3 · 共享前缀抽样 35%](w3/kv35/report.md)** 在 Qwen-Plus B 的 10 分钟窗口内保持原始时间戳。每份样本有 176 条预热、944 条计分。6P + 6D 与 7P + 5D 使用相同的 10 份样本和 10 个调度种子。[抽样检查](w3/kv35/sampling.png) · [6P + 6D 延迟矩阵](w3/kv35/w3-6p6d-latency.png) · [7P + 5D 延迟矩阵](w3/kv35/w3-7p5d-latency.png) · [尾延迟散点图](w3/kv35/pareto.png) · [分样本数据](w3/kv35/by_sample.csv) · [配对比较](w3/kv35/comparison.csv)

**[W3 降速对照 · 7P + 5D 与 6P + 6D](w3/7p5d/report.md)** 保持 Qwen-Plus B 窗口、35% 到达速率和 96 张模拟 A100 不变。Cache × Cache 的平均 Decode 批大小从 2.39 增至 2.88，TTFT P90 从 1.501 秒降至 1.301 秒，TPOT P99 从 40.50 增至 41.28 ms/token。两种分配的这个组合都未超出 GPU KV 水位。[压力图](w3/7p5d/pressure.png) · [散点图](w3/7p5d/pareto.png) · [延迟矩阵](w3/7p5d/paper-matrices/w3-plusB-7p5d-latency.png) · [配对比较](w3/7p5d/comparison.csv)

**[W3 降速对照 · Qwen-Plus B](w3/report.md)** 使用 6 个 Prefill 和 6 个 Decode 引擎，按原到达速率 35% 回放全部 3,199 条请求。固定 Prefill，Decode 选 Cache 的 TPOT P99 在 8 行中均最低。[延迟矩阵](w3/paper-matrices/w3-plusB-latency.png) · [KV 复用率](w3/paper-matrices/w3-plusB-reuse.png) · [散点图](w3/pareto.png) · [逐种子数据](w3/runs.csv) · [复核与绘图](w3/plot-notes.md)

最新结果见[单窗口与多条 Prefill 组批重测](single-window/README.md)。[W1 的 15 分钟与 20 分钟对比](single-window/w1-kv80-15min/report.md)采用每引擎 512 GiB 主存 KV。以下为原始双窗口结果。

历史主实验收录 **W1 到达速率 0.8×** 和 **W2 长前缀分组抽样 1/41** 两个结果。W1 保留全部请求并改变到达间隔，W2 保留原始时间戳并改变抽样比例。两组都用 E3，策略名按「服务路由 × 引擎调度」排列。

| 实验 | 结果与矩阵 | 原始精度数值 | 散点图 |
|---|---|---|---|
| W1 · 3 个服务 × 4 个共置引擎 | [报告](w1/report.md) · [矩阵 CSV](w1/matrices.csv) | [汇总](w1/summary.csv) · [880 次回放](w1/metrics.json) | [PNG](w1/w1-ttft-tpot-p90.png) · [PDF](w1/w1-ttft-tpot-p90.pdf) · [坐标](w1/latency_p90.csv) |
| W2 · 6 个服务 × 2 个预填充引擎 | [报告](w2/report.md) · [矩阵 CSV](w2/matrices.csv) | [汇总](w2/summary.csv) · [分长度](w2/by_length.csv) · [8,000 次回放](w2/metrics.json) | [PNG](w2/w2-short-long-ttft-p90.png) · [PDF](w2/w2-short-long-ttft-p90.pdf) · [坐标](w2/latency_p90.csv) |

## W1 · 前缀复用与生成延迟

选取多轮编程助手日志，保留 6,057 条请求，按原到达速率的 80% 回放。Cache × Cache 的 TTFT P90 为 **1.980 秒**，TPOT P90 为 **41.57 ms/token**，两项均为可比组合中最低。该组合有 **2/20 个窗口超过 GPU KV 容量**，峰值 362,496 tokens。帕累托前沿只考虑图中两项指标，未加容量筛选。模拟结果不能视作无抢占条件下的实机性能保证。

![W1 共置工作负载的 TTFT 与 TPOT](w1/w1-ttft-tpot-p90.png)

## W2 · 长短请求的等待时间

保留原始到达时间，按 32K 前缀分组取 1/41 的请求。[10 份样本](w2/sampling.csv)每份计分 2,697 条，各使用 10 个调度种子。固定 Dynamic，服务路由从 Cache 改为 Length 后，短请求首字 P90 从 **1.133 秒降至 0.153 秒**，长请求从 14.540 秒升至 15.276 秒。以未舍入数值计算，短请求下降 86.50%，长请求增加 5.07%。短、长两项延迟的帕累托前沿由 Length × Dynamic、Cache × Dynamic 和 Cache × Cache 构成。所有组合的活动页峰值都未超过 GPU KV 容量。

![W2 短请求与长请求的首字延迟](w2/w2-short-long-ttft-p90.png)

## 计时与资源

- 以 8 张 A100-SXM4-80GB 在单机实测，拟合 Qwen3-235B-A22B BF16 TP8 的执行耗时。回放在服务器上模拟 12 个引擎，合计 96 张卡。原始日志的模型名用来标明请求来源。
- [Frontier 训练包与拟合入口](../../simulator/frontier/profiles/a100/README.md)使用固定版本 `6bf5e3412b0af26a3df3b78947fc60a70b3db8b2`。预测逐步调用原生模型，无整步查表插值。纯 Decode 使用 FULL_DECODE_ONLY，捕获宽度为 1、2、4、8、16、24、32。预填充和混合步骤使用 eager。YaRN 5 倍，上下文上限 163,840，每步最多 8,192 token、32 条请求。
- 单卡 81,920 MiB，每个 TP8 引擎的 GPU KV 为 20,176 页 × 16 tokens，合计 322,816 tokens。E3 准入阈值亦为 322,816。每引擎另有 1 TiB 主机缓存，合并池共 3,178,512 tokens。缓存池可驱逐的前缀与 GPU 上活动、预留的页分别统计。未模拟主机换页、抢占和重算成本。
- E3 启用修订策略、前缀估计和周期上报。服务负载每 1 秒采样，上报延迟为 0，前缀估计 TTL 为 900 秒。服务层缓存权重为 10，Length 偏好权重为 5，引擎层前缀匹配权重为 20。路由使用估计值，结果中的复用量取实际命中。
- 配对调度种子为 7、17、27、37、47、57、67、77、87、97。W2 另取抽样种子 0–9，`metrics.json` 用「抽样种子/调度种子」标识回放。每次先合并两窗计分请求，再求分位数，最后对各次回放等权平均。CSV 中 `_ms` 为毫秒，`_pct` 为百分数。散点图按未舍入均值同时最小化横纵轴，橙色菱形标记帕累托最优点，蓝色圆点标记其余可比组合，虚线框对应局部放大范围。

## 复核和重画

在仓库根目录使用项目 Python 环境。重建数值报告与图片只读两个归档的汇总记录，无需 GPU、请求日志或 Frontier 子模块。训练包核验也可独立运行。

```bash
python -B -m tools.a100_report
python -B tools/a100_plot.py
python -B -m unittest metrics.test_a100
python -B simulator/frontier/profiles/a100/refit.py --verify
```

若持有本次服务器导出的原始统计档，`python -B -m tools.a100_report --source <归档根目录>` 可重新提取公开记录。该命令只读取 `raw/w1-80.json.gz`、`raw/w2-41.json.gz` 和 `sampling/samples-d41.csv`，校验后保留策略、种子、汇总指标和容量统计。报告开头的实验解读由人工维护，后续矩阵由脚本生成。重新拟合的四个固定形状可用于验证模型复现，集群延迟和调度差异仍是模拟结果。

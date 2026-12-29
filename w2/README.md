# W2 · 长短输入混合的 Prefill 回放

W2 用于观察长输入对短请求排队和 TTFT 的影响。模拟从请求到达、两级选址、排队到 Prefill 完成，完成时刻计作首 token 时刻。输入不需要输出长度。Decode、跨池 KV 传输和 Decode 侧反压均未模拟。

要比较两种抽样方法，请看[长前缀分组抽样](KV_SAMPLING.md)。其中给出了 6 个服务 × 每服务 2 个引擎的 E3 回放命令。下文保留按请求抽样的原实验及结果。

## 实验结果

以下历史双窗口实验选取输入长度呈双峰的在线文本请求。按窗口和预热阶段分层抽取约 5% 的流量，共 6,977 条，计分 5,528 条。其中 1,658 条短输入（≤ 2,048 token），2,280 条长输入（≥ 32,768 token），其余 1,590 条为中等输入。下图每个请求权重相同，两个主峰约为 780 和 73,400 token。

<img src="../results/w2/input_length_density.png" alt="抽样后计分请求的输入长度分布，在 780 和 73400 token 附近有两个峰" width="520">

[长度分箱 CSV](../results/w2/length_distribution.csv) · [密度图 PNG](../results/w2/input_length_density.png) · [密度图 PDF](../results/w2/input_length_density.pdf)

抽样也改变了[缓存复用的机会](../results/w2/prefix_reuse.csv)。固定同一批计分请求，假设所有早到请求立即发布前缀，且全局缓存容量无限，保留完整历史时可复用 80.36% 的输入 token。只保留抽样历史后降至 27.09%。下表的实际模拟复用率还受路由、执行进度和引擎缓存容量影响。

| 路由 × 引擎 | 整体 P90（秒）↓ | 短 P90（秒）↓ | 长 P90（秒）↓ | KV 复用率 | 2 秒达标率 |
|---|---:|---:|---:|---:|---:|
| Weighted × Fixed | 24.050 | 21.307 | 26.987 | 6.66% | 21.16% |
| Cache × Cache | 9.453 | 4.100 | 11.830 | 17.28% | 50.71% |
| Cache × Dynamic | **★ 8.836** | 3.472 | **★ 11.414** | 15.70% | 51.86% |
| Length × Cache | 9.983 | 0.472 | 13.204 | 16.83% | 57.05% |
| Length × Dynamic | 9.542 | 0.286 | 12.340 | 15.67% | **★ 57.55%** |
| Cache × Isolated | 237.251 | **★ 0.115** | 293.615 | 14.01% | 52.51% |

三列 P90 均指 TTFT，整体包含中等输入。★ 标出 36 个可比组合中最低的延迟和最高的达标率。Cache × Dynamic 比 Cache × Cache 的排队 P90 少 0.611 秒，整体 P90 降低 6.52%。

将 Cache × Dynamic 换成 Length × Dynamic 后，短请求 P90 降低 91.77%，长请求 P90 增加 0.925 秒，2 秒达标率提高 5.69 个百分点。10 个配对种子中这三项变化的方向一致。图中另三个帕累托最优组合都采用 Isolated，长请求 P90 均超过 280 秒。

![W2 短请求与长请求的 P90 TTFT，越靠左下越好](../results/w2/w2-short-long-ttft-p90.png)

[80 组矩阵](../results/w2/report.md) · [汇总 CSV](../results/w2/summary.csv) · [分长度 CSV](../results/w2/by_length.csv) · [分种子指标](../results/w2/metrics.json) · [坐标](../results/w2/latency_p90.csv) · [PNG](../results/w2/w2-short-long-ttft-p90.png) · [PDF](../results/w2/w2-short-long-ttft-p90.pdf)

仅重画散点图可运行 `python -m w2.plot --results results/w2/metrics.json --output artifacts/replot/w2`。生成输入密度图需要请求长度，见下方 `w2.analyze` 示例。

## 使用本地 trace

按[根目录说明](../README.md#使用本地-trace)准备环境。将输入放入 `w2/trace/`，从仓库根目录运行 `python -m w2`。程序只读取一次日志，执行抽样、输入分析、策略回放、矩阵汇总和绘图。结果保存在 `artifacts/w2/`。也可以直接指定外部文件。

```bash
python -m w2 --trace /path/to/requests.jsonl --workers 4
```

默认以第一条请求的到达时间向下对齐到抽样分区边界。需要固定窗口时使用 `--start-ms`，单位为毫秒。只做分析可运行 `python -m w2.analyze`，无需 Frontier 或编译器。

## 合成示例与分步命令

在仓库根目录执行。回放使用 CPU，需安装 Python 依赖和支持 C++17 的 `c++` 编译器，可用环境变量 `CXX` 指定编译器。以下命令使用合成请求与合成耗时，仅用于验证流程。

```bash
python -m pip install -r requirements.txt
python -m tools.demo
python -m w2.analyze --trace artifacts/demo/w2.jsonl --start-ms 0 \
  --window-ms 60000 --warmup-ms 6000 --sample-denominator 1 --output artifacts/demo/w2
python -m w2.run --trace artifacts/demo/w2.jsonl --start-ms 0 \
  --window-ms 60000 --warmup-ms 6000 --sample-denominator 1 \
  --timing-dir artifacts/demo/timing --output artifacts/demo/w2 --workers 2
python -m metrics.report --results artifacts/demo/w2/results.json --output artifacts/demo/w2
python -m w2.plot --results artifacts/demo/w2/results.json --output artifacts/demo/w2
python -m unittest w2.test_w2
```

使用自己的请求时，将 `--trace` 和 `--start-ms` 换为数据文件与起点。按 [Frontier 说明](../simulator/frontier/README.md) 生成计时表，回放时指定 `--timing-dir artifacts/timing`。分析无需计时表。两条命令使用相同的窗口和抽样参数，建议为每组设置指定独立的输出目录。

## 数据与抽样

输入为逐行 JSON，可用 gzip 压缩。支持以下两种格式。

### 原始块哈希日志

直接读取 `timestamp`（秒，支持小数）、`request_id`（字符串或整数）、`input_length` 和按序排列的 `input_block_hash_ids`。如有 `type` 字段，须为 `text`。每条记录应提供 `ceil(input_length / 256)` 个标识。加载时会剔除不足一个完整块的尾部标识。

### 标准化输入

| 字段 | 要求 |
|---|---|
| `request_id` | 全程唯一的非空字符串，用于抽样和配对随机数 |
| `arrival_ms` | 有限数值，单位毫秒，与 `--start-ms` 使用相同时间原点 |
| `input_tokens` | 正整数，超过 163,840 的请求在抽样前剔除 |
| `block_hashes` | 按输入顺序排列的完整块标识，恰好 `floor(input_tokens / 256)` 项，整份输入统一为整数或非空字符串。相同块使用稳定标识，只有从第一个块开始连续相同才可复用 |

默认从起点连续回放 1,200,000 ms，前 120,000 ms 预热一次。中点不清空缓存或队列。为固定样本，仍将原始时间轴均分为两个抽样分区，分别按前 120,000 ms 和其余时间分层。第二个分区开头的请求也计分。选好样本后按原到达时间合并并重建全局前缀索引。`--windows 2` 可复现两个独立窗口，每段默认 600,000 ms。`--window-ms` 始终指单个回放窗口的长度。

普通抽样按每层请求数除以 `--sample-denominator` 后四舍五入，选取 `SHA256("w2:{sample_seed}:{request_id}")` 最小的对应数量。分母默认 20，种子 `--sample-seed` 默认 0。小样本可设分母为 1 保留全部请求。A100 的 1/41 实验使用 `w2.kv` 的 grouped 样本，长请求按前 32K token 分组，短、中请求保留原抽样方式。

## 模型与指标

- 9 个等权服务，每个服务 2 台 TP8 引擎，共 144 张 H200。使用 Qwen3-235B-A22B 的计时表。每引擎独立缓存 4,468,288 token，含 1 TiB DRAM 等效扩容，忽略与 HBM 间的传输开销。
- Length 路由中 S0 接收不超过 49,152 token 的输入，S1–S8 接收至少 12,288 token 的输入。重叠区按 24,576 的偏好分界、负载和缓存选址。Isolated 在每个服务内以 24,576 为界，长短各占一台引擎。
- 策略选址读取到达时的缓存快照。执行开始时重新检查本地缓存，按完整的 256-token 块复用，至少重算一个 token。未命中部分按每步最多 8,192 token 分块，历史模式用单条计时表。[原生多条 Prefill](../simulator/README.md#多请求-prefill-组批) 可共享剩余预算与同批完整前缀，直接调用 Frontier 预测整步时间。外部路由在 Prefill 完成后看到新前缀。
- 矩阵包含 8 × 10 个组合，其中 36 个参与排名。无用户或会话标识时，User、HRW 回退到 Weighted，Sticky 使用随机桶。仅模拟 Prefill 时 TPS 等效 Dynamic，Multi 等效 Cache，PD 仅模拟选址。这些行或列保留供核对，均不参与排名。
- 每种子汇集全部计分期到达的请求，以最近秩计算各分位数，等待所有请求完成。TTFT 包含排队和执行两段，达标线为 2 秒。KV 复用率为复用 token 总数除以输入 token 总数。吞吐按计分期内完成的请求和对应输入量统计，含预热期到达且在计分期完成的请求。GPU 利用率与 MFU 仅统计计分期内的执行部分。矩阵报告取 10 个配对种子的均值。

## 输出

- `w2.analyze` 生成 `workload.json`、`length_distribution.csv` 及 `input_length_density.pdf` / `.png`。长度分布对比抽样前后的计分请求，图中的纵轴为抽样后输入长度的 log₂ 概率密度。
- `locality.json` 估计到达时可复用的输入 token 占比。假设全局共享无限容量缓存，严格早到的请求立即发布完整前缀。比较全量请求、抽中请求保留全量历史、抽中请求仅保留抽样历史三种情况。后两者之差反映抽样移除历史带来的变化，单位为百分点。实际复用率另由回放计算。
- `w2.run` 写入 `results.json`，`metrics.report` 输出 `report.md`、`summary.csv` 和 `by_length.csv`。分析分组采用短输入 ≤ 2,048、长输入 ≥ 32,768，其余为中等。空组的指标记为 `null`。
- `w2.plot` 需要短、长两组均有计分请求，输出两组 P90 TTFT 的散点图及坐标。

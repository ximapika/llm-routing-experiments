# W1 多轮请求回放

W1 用带输出长度的请求评估两层调度，适合前缀重复较多的多轮对话或工具调用。服务层先选服务，服务内再排队和分配引擎。每个引擎同时执行 prefill 和 decode，回放保留原始到达间隔。

## A100 单窗口结果

[80% KV 前缀抽样的 88 个组合](../results/a100/single-window/w1-kv80/report.md) · [W1 DRAM 容量对比](../results/a100/single-window/w1-kv80-dram/report.md) · [W1 512 GiB 短窗对比](../results/a100/single-window/w1-kv80-15min/report.md) · [完整矩阵](../results/a100/single-window/w1-kv80/matrices.csv) · [GPU KV 超限图](../results/a100/single-window/w1-kv80/gpu-kv-over.png) · [与 0.8× 缩放对比](../results/a100/single-window/w1-kv80/vs_rate.csv)

在 10 份样本、每份 10 个调度种子下，Cache × Cache 的平均 TTFT P90 为 1.965 秒，TPOT P90 为 40.63 ms/token，均为可比组合中最低。100 次 CPU 模拟中有 14 次超过 GPU KV 容量。

## 历史双窗口结果

多轮编程助手请求中，相邻轮次经常重复工具定义和历史消息。本次回放沿用原始到达间隔，两个窗口共 6,057 条请求，预热后计分 4,833 条。按工具和消息估算前缀，未人工添加共同前缀。

| 路由 × 引擎 | P90 TTFT（秒）↓ | P90 TPOT（ms/token）↓ | KV 复用率 | 输出 token/s | 联合 SLO 达标率 |
|---|---:|---:|---:|---:|---:|
| Weighted × Fixed | 3.076 | 187.32 | 46.45% | 853.75 | 6.68% |
| Cache × Cache | **★ 1.128** | 127.23 | 79.68% | 869.85 | 3.96% |
| Balanced × Cache | 1.186 | 127.07 | 79.98% | 872.18 | 4.01% |
| User × Isolated | 456.213 | **★ 125.67** | 81.43% | 693.88 | 2.32% |

表中列出基线和三个帕累托最优组合，★ 标出 56 个可比组合中的单项最低延迟。Cache × Cache 在 10 个种子下的两项 P90 均低于基线，均值分别降低 63.34% 和 32.08%。Balanced × Cache 的 TPOT 均值仅低 0.16 ms/token，10 个种子中有 5 次更快。

联合 SLO 要求同一请求同时达到 TTFT 和 TPOT 门槛。模型预测单请求纯 decode 一步约 108 ms，已经超过 100 ms 门槛。P90 改善并不保证更多请求能同时达标。

![W1 首 token 延迟与逐 token 延迟的帕累托前沿](../results/w1/w1-ttft-tpot-p90.png)

[88 组矩阵](../results/w1/report.md) · [汇总 CSV](../results/w1/summary.csv) · [分种子指标](../results/w1/metrics.json) · [坐标](../results/w1/latency_p90.csv) · [PNG](../results/w1/w1-ttft-tpot-p90.png) · [PDF](../results/w1/w1-ttft-tpot-p90.pdf)

仅重画这张图可运行 `python -m w1.plot --results results/w1/metrics.json --output artifacts/replot/w1`。

## 使用本地 trace

按[根目录说明](../README.md#使用本地-trace)准备环境。把一份输入放在 `w1/trace/`，从仓库根目录执行 `python -m w1`。命令会执行一次连续回放、生成矩阵和散点图，输出到 `artifacts/w1/`。也可以直接读取外部文件。

```bash
python -m w1 --trace /path/to/requests.json.gz --workers 4
```

默认按原始日志首条记录的 `__time__`（秒）或标准输入首条记录的 `arrival_ms` 向下对齐到 10 分钟分区边界（窗口短于 10 分钟时按窗口长度对齐）。请求的到达时刻仍取各自的就绪时间。日志时间无序或需要固定区间时，请传入 `--start-ms`。

大型原始日志可用 `--index` 指定行索引以加速筛选。使用默认目录时会自动检测 `w1/trace/index/requests.jsonl.gz`。索引每行含 `source_line`（从 1 起）、`model`、`status`、`request_id`、`ready_ms`、`input_tokens` 和 `output_tokens`。程序核对选中行与原日志是否相符。没有索引时会流式扫描文件。

## 按 KV 前缀分组抽样

`python -m w1` 和 `python -m w1.run` 共用[抽样实现](kv_sample.py)。默认保留所有请求，保持原始速度。两种调压参数互斥。

| 参数 | 保留的请求 | 到达时间 | 原始 20 分钟 trace 的回放时长 |
|---|---|---|---|
| `--sample-fraction 0.8` | 按共享前缀抽取 80% | 不变 | 1,200 秒，预热 120 秒 |
| `--rate 0.8` | 全部请求 | 到达间隔乘以 1.25 | 1,500 秒，预热 150 秒 |

以下命令使用[原生 A100 运行环境](../simulator/README.md#a100-运行方式)和默认 trace 目录，按[80% 抽样全矩阵](../results/a100/single-window/w1-kv80/report.md)的配置生成 10 份样本。使用新的拟合目录。该命令回放全部 88 个策略组合，共 8,800 次模拟。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -B -m w1 --mode e3 --legacy-pd --multi-prefill --workers 8 \
  --start-ms 1792636200000 --windows 1 \
  --sample-fraction 0.8 --sample-seed 0 --samples 10 --candidates 16 \
  --a100-fit-work artifacts/w1-kv80-fit --output artifacts/w1-kv80
```

每个窗口先用完整输入构建页索引，再按 4,096 token 前缀分组。对超过 64 条请求的组，依次按 8,192、12,288、16,384 token 细分。输入短于下一级阈值或最终仍在超大组中的请求按请求 ID 独立抽样。保留原时间顺序、前缀页、用户字段和路由抽签。每次从空缓存开始，只有入选请求参与执行并填充缓存。

每组可以跨过预热边界。按目标比例分别对总请求数和预热请求数做 Python `round`，计分配额等于两者之差。按种子和候选编号为每组生成哈希顺序，整组填充两个配额。只在满足配额的候选中按输入及输出 token 总量和每分钟请求数相对目标的偏差选样，不读取缓存命中或延迟。所有候选都无法填满时会报错，可增加 `--candidates` 或调整比例。双窗模式按窗口独立选样。

- `--sample-fraction` 取值大于 0 且不超过 1。`--sample-seed` 默认 0，`--samples` 默认 1，`--candidates` 默认 16。抽样种子与调度种子相互独立。
- 1 份样本直接写入输出目录的 `results.json`。多份样本各写入 `sample-<抽样种子>/results.json`，顶层 `results.json` 使用 `抽样种子/调度种子` 作为配对标识。每次回放独立计算分位数，报告对所有种子组合等权取平均。`python -m w1` 自动生成汇总报告与散点图，`python -m w1.run` 只写回放结果。
- 每份样本的 `sampling` 记录分组阈值、抽样配置、候选编号、输入偏差和原始窗口指纹，`windows` 记录选中请求的计数及指纹。原 W1 的 10 份 80% 样本各保留 4,846 条，预热 486 条，计分 4,360 条。

服务器未安装 Matplotlib 时，`python -m w1` 仍会输出 JSON、报告和矩阵。在有 Matplotlib 的环境中使用 `python -m w1.plot --results artifacts/w1-kv80/results.json --output artifacts/w1-kv80` 补画散点图，无需重跑模拟。

## 合成示例与分步命令

在仓库根目录安装 `requirements.txt` 后执行以下命令。示例请求和计时表均为合成数据，仅用于验证流程。

```bash
python -m tools.demo
python -m w1.run --trace artifacts/demo/w1.jsonl --start-ms 0 \
  --window-ms 60000 --warmup-ms 6000 --workers 2 \
  --timing-dir artifacts/demo/timing --output artifacts/demo/w1
python -m metrics.report --results artifacts/demo/w1/results.json --output artifacts/demo/w1
python -m w1.plot --results artifacts/demo/w1/results.json --output artifacts/demo/w1
```

正式实验先[生成 Frontier 计时表](../simulator/frontier/README.md)，将 `--timing-dir` 改为 `artifacts/timing`，换用自己的请求文件、起点和输出目录。默认连续取一个左闭右开的 1,200,000 ms 窗口，仅前 120,000 ms 预热。全程共用一份前缀索引，缓存、排队和解码状态在中点延续。原 trace 的 6,057 条请求中计分 5,449 条。`--rate 0.8` 将到达间隔和计时区间乘以 1.25，保留全部请求。指定 `--windows 2` 恢复两段各 600,000 ms、独立预热的旧回放。若另设 `--window-ms`，它表示每段时长。检测到 `c++` 时启用 C++17 页缓存，可加 `--python-pool` 使用纯 Python。单元测试用 `python -m unittest w1.test_replay`。

## 输入

两种格式均为逐行 JSON，支持 gzip 压缩。

### 原始访问日志

程序自动识别带 `request_params` 的记录，通过 `--model` 选择模型，默认 `qwen3-coder-plus`。保留状态码为 `1000` 且输入和输出长度均为正的请求。就绪时间来自请求头，消息和工具定义来自请求负载，长度取响应的 `usage`。程序也识别嵌套的 JSON 字符串。无索引扫描时，损坏的访问日志记录会被跳过并汇报数量。

### 标准化输入

UTF-8 JSONL 或 `.jsonl.gz`，每行一条请求。按 `arrival_ms`、`request_id` 排序，同一条请求只出现一次。

```json
{"request_id":"r1","arrival_ms":120000,"input_tokens":35,"output_tokens":8,"block_hashes":["p0","p1"],"session_id":"s1","user_id":"u1","affinity_bucket":42}
```

- `request_id` 为非空字符串，`arrival_ms` 与 `--start-ms` 使用同一毫秒时钟。输入和输出 token 数均为正整数，输出数包含首 token。
- `block_hashes` 从输入开头按顺序列出完整的 16-token 页，长度为 `input_tokens // 16`。页标识可用整数或非空字符串。两个请求一旦前缀分叉，后续相同页也不会复用。
- 没有页哈希时，可以直接提供非空 `messages` 数组和可选的 `tools` 数组。每条消息需有 `role`。程序将非空工具列表和消息按键排序、紧凑编码为 UTF-8 JSON，依次拼接，通常每 1,024 字节计算链式摘要。按字节占比估算 token 边界，复用相同字节前缀首次观测到的边界，再转为整页。这种近似可能偏离分词器结果。两种输入同时存在时以页哈希为准。
- 可选的 `session_id` 和 `user_id` 使用非空字符串。Sticky 与 Isolated 优先按会话、其次按用户分桶，两者缺失时随机分桶。User 使用用户标识，HRW 使用整数 `affinity_bucket`（0–99,999），各自缺失时回退到 Weighted。这些字段只影响调度，不补写共同前缀。

## 配置和结果

固定 Qwen3-235B-A22B、H200、TP8。3 个服务各有 4 个引擎，共 96 张卡。每引擎用 1 TiB DRAM 直接扩展 HBM，忽略层间传输，合计容纳 4,468,288 个 KV token。活跃请求占用的页不能淘汰，其余页按 LRU 回收。只在首 token 完成时发布可复用的输入页，命中时仍为 logits 至少计算一个输入 token。

每步合计最多 8,192 token。先为活跃 decode 请求各留一个 token，默认将剩余预算用于一条请求的未命中输入。启用 [原生多条 Prefill](../simulator/README.md#多请求-prefill-组批) 后会继续装入队列中的请求，最后一条可跨步执行。服务层和引擎层 Cache 命中权重分别为 10 和 20。每引擎最多 32 条活跃请求，常规连续批处理最多同时准入 4 条待处理的 prefill。

`results.json` 记录 8 种路由 × 11 种引擎策略 × 10 个种子的逐窗结果。每个种子用全部计分请求取分位数，报告对种子取均值。延迟按计分期内到达的请求统计至排空，吞吐按计分期内完成的请求统计。KV 复用率为实际复用的输入 token 数除以总输入 token 数。SLO 要求 TTFT ≤ 2 秒、TPOT ≤ 100 毫秒，单 token 输出只判 TTFT。

`summary.csv` 和 `report.md` 展示全部组合，沿用固定排名范围，排除 HRW 行及 Multi、PD、Stage 列。P90 散点图仅绘制其余 56 组并导出 PDF、PNG 和坐标。绘图需要计分请求中至少一条输出超过一个 token。

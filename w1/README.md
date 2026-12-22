# W1 多轮请求回放

W1 用带输出长度的请求评估两层调度，适合前缀重复较多的多轮对话或工具调用。服务层先选服务，服务内再排队和分配引擎。每个引擎同时执行 prefill 和 decode，回放保留原始到达间隔。

## 实验结果

多轮编程助手请求中，相邻轮次经常重复工具定义和历史消息。本次回放沿用原始到达间隔，两个窗口共 6,057 条请求，预热后计分 4,833 条。按工具和消息估算前缀，未人工添加共同前缀。

| 路由 × 引擎 | P90 TTFT（秒）↓ | P90 TPOT（ms/token）↓ | KV 复用率 | 输出 token/s | 联合 SLO 达标率 |
|---|---:|---:|---:|---:|---:|
| Weighted × Fixed | 3.076 | 187.32 | 46.45% | 853.75 | 6.68% |
| Cache × Cache | **★ 1.128** | 127.23 | 79.68% | 869.85 | 3.96% |
| Balanced × Cache | 1.186 | 127.07 | 79.98% | 872.18 | 4.01% |
| User × Isolated | 456.213 | **★ 125.67** | 81.43% | 693.88 | 2.32% |

表中列出基线和三个帕累托最优组合，★ 标出 56 个可比组合中的单项最低延迟。Cache × Cache 在 10 个种子下的两项 P90 均低于基线，均值分别降低 63.34% 和 32.08%。Balanced × Cache 的 TPOT 均值仅低 0.16 ms/token，10 个种子中有 5 次更快。

联合 SLO 要求同一请求同时达到 TTFT 和 TPOT 门槛。模型预测单请求纯 decode 一步约 108 ms，已经超过 100 ms 门槛。P90 改善并不保证更多请求能同时达标。

![W1 首 token 延迟与逐 token 延迟的帕累托前沿](../published/w1/w1-ttft-tpot-p90.png)

[88 组矩阵](../published/w1/report.md) · [汇总 CSV](../published/w1/summary.csv) · [分种子指标](../published/w1/metrics.json) · [坐标](../published/w1/latency_p90.csv) · [PNG](../published/w1/w1-ttft-tpot-p90.png) · [PDF](../published/w1/w1-ttft-tpot-p90.pdf)

仅重画这张图可运行 `python -m w1.plot --results published/w1/metrics.json --output artifacts/replot/w1`。

## 运行示例

在仓库根目录安装 `requirements.txt` 后执行以下命令。示例请求和计时表均为合成数据，仅用于验证流程。

```bash
python -m common.demo
python -m w1.run --trace artifacts/demo/w1.jsonl --start-ms 0 \
  --window-ms 30000 --warmup-ms 6000 --workers 2 \
  --timing-dir artifacts/demo/timing --output artifacts/demo/w1
python -m common.report --results artifacts/demo/w1/results.json --output artifacts/demo/w1
python -m w1.plot --results artifacts/demo/w1/results.json --output artifacts/demo/w1
```

正式实验先[生成 Frontier 计时表](../frontier/README.md)，将 `--timing-dir` 改为 `artifacts/timing`，换用自己的请求文件、起点和输出目录。默认连续取两个 600,000 ms 窗口，各自从空缓存开始，前 120,000 ms 预热。窗口左闭右开，每窗预热后都需要有请求。检测到 `c++` 时启用 C++17 页缓存，可加 `--python-pool` 使用纯 Python。单元测试用 `python -m unittest w1.test_replay`。

## 输入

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

每步合计最多 8,192 token。先为活跃 decode 请求各留一个 token，剩余预算用于一条请求的未命中输入，长输入分步执行。服务层和引擎层 Cache 命中权重分别为 10 和 20。每引擎最多 32 条活跃请求，常规连续批处理最多同时准入 4 条待处理的 prefill。

`results.json` 记录 8 种路由 × 11 种引擎策略 × 10 个种子的逐窗结果。每个种子先合并两窗样本再取分位数，报告对种子取均值。延迟按计分期内到达的请求统计至排空，吞吐按计分期内完成的请求统计。KV 复用率为实际复用的输入 token 数除以总输入 token 数。SLO 要求 TTFT ≤ 2 秒、TPOT ≤ 100 毫秒，单 token 输出只判 TTFT。

`summary.csv` 和 `report.md` 展示全部组合，沿用固定排名范围，排除 HRW 行及 Multi、PD、Stage 列。P90 散点图仅绘制其余 56 组并导出 PDF、PNG 和坐标。绘图需要计分请求中至少一条输出超过一个 token。

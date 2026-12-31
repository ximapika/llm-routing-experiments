# W3 5P + 3D，Decode Length 32K、0% 扩展

## 实验设置

- 使用 Qwen-Plus B 窗口，按共享前缀抽取 36% 的请求。10 份样本各使用 10 个调度种子。每格 100 次回放先逐次计算 TTFT P90 和 TPOT P99，再等权平均。原始到达时间不变。各样本来自同一时间窗口，不能当作 10 个独立生产窗口。
- 本轮只改变 Decode 的 Length 策略。参数覆盖在 length32.py 中，长度基准为 32,768 token，两个方向的额外扩展 E/F 均为 0%。公式里的 Z、A、B、C、D 分别为 0、32768、32768、ln(4)、65536。输入长度按原始 prompt 计算。Prefill Length 保持 24,576 token 和 100% 扩展。PD 对所有通过负载与预算筛选的 P 实例评分。
- D0/D1/D2 的初选区间分别约为 1～65,536、19,248～84,784、49,802～115,338。更长输入归入末桶。重叠区同时参考长度亲和度、请求负载与逻辑 token 水位。E/F 也控制跨队列取任务的范围。此处仍允许 D0 从三个队列取任务，D1 从 Q1 和 Q2 取，D2 只能取 Q2。
- 32K、0% 是扫描后选取的窄窗口配置，适合观察负载不均衡。该点没有经过独立窗口验证。默认配置的完整矩阵已另行归档。本目录的 `length_baseline.csv` 保留了默认 Length 列，可直接复核参数对照。模拟为 A100 TP8，使用原生 Frontier 逐步计时。实测的 Decode 整步存在误差，未能验证该 W3 窗口在真机集群上的端到端排名。

## 论文版 8 × 9 延迟矩阵

执行 `python3 -B plot_sigcomm.py` 从原始 6,400 条回放和额外 800 条 DenseBalanced 回放生成独立的 `latency-sigcomm.pdf`、`latency-sigcomm.png` 和 `latency-sigcomm.csv`。详见[策略说明和图注](SIGCOMM.md)。以下命令针对原 8 × 8 版本。

## 结果复核

在当前结果目录执行以下命令。汇总只依赖 Python 标准库，图表使用 Matplotlib 和 NumPy，优先 Times New Roman。压缩回放文件可由分析脚本直接打开。

```bash
shasum -a 256 -c SHA256SUMS
python3 -B analyze.py
python3 -B report.py
python3 -B plot_matrices.py
python3 -B pareto.py
python3 -B comparison.py
```

每个 CSV 中 P 表示 Prefill，D 表示 Decode。ttft90 以秒计，p99_ms 为 ms/token。kv_over 为超限回放数，kv_max 为单个引擎的峰值 token 数。† 对应任一回放的活跃及预留 KV 峰值超过 322,816 token。每个单元格均保留全部 100 次回放。排名和帕累托前沿只纳入 kv_over 为零的组合，图中颜色的上限不截断数值。

- runs.csv.gz、by_sample.csv、summary.csv 分别是每次回放、样本内均值、每组策略汇总。matrices.csv 保存全部指标矩阵。
- paired.csv 是同样本同种子下只更改一侧的配对结果，rank.csv 与 pareto.csv 保存排名和前沿。多组的精确数值可能重合。
- length_baseline.csv 和 length_change.csv 保存原配置下的 Length 列和本轮逐行对照。comparison.png 显示参数改变前后的 TPOT P99。
- sampling.json 对应分组抽样记录，source.json 为匿名来源摘要。原始 trace、逐请求 ID、缓存页号以及样本首末请求的精确到达偏移不随结果分发。

完整工作区归档含 CPU 回放入口、冻结源码清单、输入摘要、原生计时器校验和原始输出。交叉核验使用原完整回放和先前的 Length 参数扫描，逐项对照 5,600 条未更改的回放与 200 条已有 32K、0% 结果。交叉核验不向新矩阵追加数据。

# 5P + 3D、36% 的完整矩阵复核

## 数据与图表

在本目录执行。汇总使用 Python 标准库，绘图使用 Matplotlib 3.10。图表优先使用 Times New Roman，字体或后端变化会影响成图摘要。

```bash
shasum -a 256 -c SHA256SUMS
python3 -B analyze.py
python3 -B -c 'from analyze import repeated_measurements; repeated_measurements()'
python3 -B report.py
python3 -B plot_matrices.py
python3 -B pareto.py
```

- `runs.csv` 或 `runs.csv.gz` 包含全部 6,400 条回放统计，各组合都有 10 份样本（0 至 9），每份都使用 10 个路由种子（7、17、…、97）。全量矩阵重新模拟了前次扫描的 10 组。上述第三条命令读取相邻的 5p3d-sweep 目录，对比同键的 1,000 条历史记录。重复实验仅用于校验。独立打包本目录时，可保留 repeat_check.csv 并跳过第三条命令。
- `sampling.json` 保存分组、序号摘要和计分流量。35% 扫描的历史校验文件仅用于确认源窗口一致。此次只选 36% 的原始请求，时钟保持 1×。从 256 token 开始按共同前缀分组，对超过 64 条的组向更深层细分。整组装入配额，每个样本比较 128 个确定性排列，仅按逐分钟请求量及输入、Decode token 量偏差选择。共享较短前缀的不同子组可能分别入选。未选请求不会预热。
- `summary.csv` 是 64 个组合的均值与极值，`by_sample.csv` 是 640 行样本内均值，`matrices.csv` 按指标分组。`seeds` 为行内聚合的总运行次数，`samples` 和 `routing_seeds` 记录两个维度的数量。ttft90 为 TTFT P90 秒数，p99_ms 和 tpot_ms 分别为 TPOT P99 和 P95，单位为 ms/token。mean_wait 为每个需要 Decode 的计分请求在 D 准入之前的平均等待毫秒数。p_hit 和 d_hit 是比例，带 _pct 的列是百分数。
- `paired.csv` 比较只改变一个阶段策略的配对结果。reduction_pct 是 100 ×（1 − 本组均值 / 参照均值）。lower_runs 为 100 次配对中的低值次数，lower_samples 为 10 份样本内按路由种子平均后低值的份数。both_safe 仅作敏感性检查，使用双方均未超限的配对回放。主结果均保留 100 次。
- `rank.csv` 在未超限组合内按未舍入值排名，完全相同的值并列。帕累托最优表示没有另一个合规策略在 TTFT P90 与 TPOT P99 两项上都不差且至少一项更好。图中重叠点见 pareto.csv。kv_over 是超过 322,816 token 的回放数量。d_upper_bound 将每条在途请求视为独占完整上下文，可能重复计算共享页，未用于超限判定。queue16_runs 统计 D 等待队列达到背压阈值的回放数。显存未超限并不保证队列稳定。

## 原生回放

工作区归档保留冻结源码清单、实验入口、预测器验证结果和原始输出。复跑需要匿名的 Qwen-Plus B 输入包、原生 Frontier 的 A100 拟合输入、分离式模拟器和对应的 CPU 环境。逐条输入及页号不随本结果目录分发。每次先校验窗口和十个输入掩码，再重新建立缓存、队列与计时状态。预热、计分和排空连续。每个 P、D 组合均实际运行。与原生预测器的一致性检查涵盖 175 个单请求和 48 个组批形状，只验证算法实现。

# 核对两组 W3 及重画图表

基线使用上级目录的 `runs.csv`、`summary.csv` 和 `source.json`。在实验工作区的独立归档下，脚本也能读取相邻的 `a100-w3-plusB-20261230`。本次 7P + 5D 只纳入同一台 CPU 主机上全量回放的结果，未合并其他节点的部分回放。计时采用 A100 的 Frontier 原生预测。每引擎硬件、槽位、预算、调度种子及原始请求不变。

## 复核

在本目录运行，使用 Python 3.11、Matplotlib 3.10 和 Times New Roman。不同的字体环境可能使图像文件的字节发生变化。

```bash
shasum -a 256 -c SHA256SUMS
python3 -B comparison.py
python3 -B report.py
python3 -B paper-matrices/plot_matrices.py
python3 -B pressure.py
python3 -B pareto.py
```

## 统计口径

- `comparison.csv` 每行一个组合。后缀 `_6p6d` 和 `_7p5d` 为对应结果，`_delta` 为新值减旧值，`_change_pct` 为相对基线变化百分比，基线为零则留空。`_lower` 和 `_equal` 是十次配对中 7P + 5D 更低和持平的次数。批大小和复用率等数值更低不代表体验更好。
- `runs.csv` 与 `summary.csv` 只含 7P + 5D。输出还包括 `matrices.csv` 中的 40 个矩阵，以及 `paired.csv` 中固定 P、同种子、组内不同 D 策略的差值。策略种子从 7 到 97，间隔 10。每次回放按请求取最近秩分位数，再对 10 次回放等权平均。`ttft90` 是秒，`p99_ms` 是 ms/token。
- `bs` 按在计分期启动的各 D 步等权平均。`slot_pct` 以时间加权，分母为计分时长乘总槽位（基线 192，新分配 160），含已准入、尚未完成传输的请求。`d_wait_share` 是 D 准入前有等待的请求比例，`mean_wait` 为所有需 D 的计分请求平均准入等待毫秒数，`d_wait99` 为 P99。KV 交接与 D 执行另计。
- `kv_over` 为单引擎活跃与预留 KV 峰值超过 322,816 token 的种子数。`d_max` 为 D 峰值，`kv_max` 为 P、D 两侧峰值中的较大者。两者跨引擎、全回放时间与种子取最大值。`p_peak`、`d_peak` 在汇总中是每次峰值的均值。内存限制在准入前检查，实际占用仍可能超限。未超限不能保证实机无抢占。
- 压力图固定 P 为 Cache。散点图展示两组各 64 个组合，并对各自十次均未超限的组合求前沿，坐标表为 `pareto.csv`。高度重合时标记会彼此遮挡。两组参考同一真实窗口，不能看成两份独立业务样本。
- `source.json` 是匿名数据的汇总信息。重放还需受控原始输入与对应的 PD 回放程序。公开的结果复核和重画不需要这些原始数据。

# W3 · 统计口径与图表复核

这份归档对应 Qwen-Plus B 单窗口在 96 张模拟 A100 上的回放。文件仅包含运行级统计、来源概要和绘图代码。图表复核使用已完成的 640 次回放，不需要访问原始消息、模型权重或 GPU。

## 从逐次结果复核

在本目录运行以下命令，需 Python 3.11 和 Matplotlib 3.10。绘图优先使用 Times New Roman。字体或图形库版本不同可能影响输出文件的字节。

```bash
shasum -a 256 -c SHA256SUMS
python3 -B report.py
python3 -B paper-matrices/plot_matrices.py
python3 -B pareto.py
```

- `runs.csv` 包含 8 种 Prefill × 8 种 Decode × 10 个种子。调度种子从 7 到 97，步长 10。每次单独计算分位数，随后等权平均。相同种子可配对比较。
- `summary.csv` 的 `ttft90` 单位为秒，`p99_ms` 为 TPOT P99，`tpot_ms` 为 TPOT P95，后两者单位为 ms/token。D 计时包含准入等待与 KV 交接。`p_hit` 和 `d_hit` 是以输入 token 为分母的小数比例。P 统计计分请求，D 排除只输出一个 token 的请求。`transfer_mean_ms` 是实际模拟传输时间的算术均值，不含传输前排队。
- `kv_max` 是观察到的单引擎活跃与预留 KV 峰值，单位为 token，跨引擎和种子取最大值。`kv_over` 统计超过 322,816 token 的种子数。`d_bound` 另按每个尚未离开 D 的请求独占完整最终上下文估计上界，可能重复计算共享页。排名以模拟页池观测为准。
- `matrices.csv` 按指标、Prefill 与 Decode 组织。延迟图对高于色条顶端的数值使用相同浅色，格内标值照常显示。`pareto.csv` 收录全部组合，排名只考虑所有运行都未超限者。左图为双对数坐标，右图以线性坐标放大低延迟区域。
- `paired.csv` 固定 Prefill 和种子比较两种 Decode。差值为目标减参考，降幅为一减目标均值与参考均值的比值，参考为零时留空。`lower` 统计目标更低的种子数。命中率和达标率的方向与延迟相反。
- `source.json` 只用于描述原始流量。匿名输入和原始请求都未包含在内。完整回放另需授权数据与本次 PD 分离回放脚本。在线命中计数无法替代共享前缀。

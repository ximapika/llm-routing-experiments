# A100 连续单窗口回放

W1 和 W2 各连续回放原日志 20 分钟，只在开头预热 2 分钟。第 10 分钟不重置队列、缓存、路由状态或调度计时。模拟器采用 A100 实测拟合的 Frontier 原生预测，开启多条 Prefill 组批，不做查表插值。所有数值是模拟结果，实际机器上的测量仅用于拟合与容量设定。

| 实验 | 结果 | 文件 |
|---|---|---|
| [W1 0.8×](w1/report.md) · 880 次 | Cache × Cache 首字 P90 为 1.903 秒，逐 token P90 为 38.57 ms。10 次中有 1 次 GPU KV 超限。 | [矩阵](w1/matrices.csv) · [策略汇总](w1/summary.csv) · [单窗与双窗对照](w1/paired.csv) · [散点图](w1/w1-ttft-tpot-p90.png) |
| [W1 保留 80% 的前缀分组抽样](w1/sampling_check.csv) · 200 次 | 两个组合的补充对照。Cache × Cache 首字 P90 为 1.965 秒，KV 复用率为 77.64%，100 次中有 14 次超限。 | [选样与限制](w1/report.md) · [逐样本汇总](w1/sampling_check.csv) |
| [W2 1/41](w2/report.md) · 8,000 次 | 固定 Dynamic，Length 相对 Cache 的短请求 TTFT P90 降低 93.34%，长请求增加 9.88%。两组合均未超限。 | [矩阵](w2/matrices.csv) · [分长度](w2/by_length.csv) · [单窗与双窗对照](w2/paired.csv) · [散点图](w2/w2-short-long-ttft-p90.png) |

W1 主实验保留全部 6,057 条请求，缩放后预热 150 秒，计分 5,449 条。W2 保留历史 10 份分组样本，每份 3,403 条，计分 3,044 条。主实验共 8,880 次，附加抽样对照不计入主矩阵。每次回放全程跟踪 GPU KV 峰值，含预热和排空。帕累托图只按延迟排名，不保证 GPU KV 可行。

对照表中的双窗基线与本次都开启了多条 Prefill 组批，W1 和 W2 分别有 6 和 7 个策略组合可以直接配对。上一级目录的历史全矩阵是单条 Prefill 结果。比较窗口设计时应使用本目录的 `paired.csv`。其中 `same` 按原计分请求复算分位数，`single` 计入原第二次预热的请求，`double` 为原双窗结果。

## 复核

从仓库根目录运行。下列命令仅使用随附汇总数据，不读取原始请求。

```bash
python -B -m tools.a100_report --single-window
python -B -m tools.a100_plot --single-window
python -B -m unittest metrics.test_a100
```

## 重跑两组主实验

W1 前缀抽样已接入正式入口。按[分组抽样命令](../../../w1/README.md#按-kv-前缀分组抽样)可复现 10 份 80% 样本。已逐条核对 10 份样本的保留标记，均与归档一致。以下 W1 主实验继续使用时间缩放。

在具备原始日志、固定版本 Frontier 与拟合依赖的 Linux 服务器上按[运行环境说明](../../../simulator/README.md)准备数据。以下示例使用新输出目录。W2 取 grouped 结果，保持 6 个服务、10 份样本和每分区 128 个候选。复现独立双窗时另设输出位置，在两个入口加 `--windows 2`。单窗口和双窗口共用抽样分区与随机种子。额外的 W1 前缀抽样是独立对照，未改变主实验的负载参数。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -B -m w1.run --mode e3 --legacy-pd --rate 0.8 --workers 8 \
  --start-ms 1792636200000 --windows 1 --multi-prefill \
  --a100-fit-work artifacts/w1-single-fit --output artifacts/w1-single
python -B -m w2.kv --mode e3 --legacy-pd --services 6 --workers 8 \
  --start-ms 1778547600000 --windows 1 --multi-prefill \
  --samples 10 --sample-denominator 41 --sample-seed 0 --candidates 128 \
  --a100-fit-work artifacts/w2-single-fit --output artifacts/w2-single
```

本次服务器分片运行还核对了匿名请求的调度抽签、Frontier 原生逐步耗时和活动 KV 峰值。公开的每次运行数据在 `w1/metrics.json` 和 `w2/metrics.json`，不含请求内容及标识。展示时对数值做了舍入，坐标和矩阵保留原精度。

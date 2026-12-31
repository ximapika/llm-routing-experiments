# A100 连续单窗口回放

## W1 真机与模拟对照

[56 组实测结果](w1-real-machine/README.md) · [策略矩阵](w1-real-machine/w1-p90-matrix.png) · [散点图](w1-real-machine/w1-ttft-tpot-p90.png) · [配对数据](w1-real-machine/summary.csv)

真机使用样本 5、调度种子 7，在 96 张 A100 上回放最后 15 分钟。下表的短窗对比中，56 组依次排空的耗时估算使用样本 0。

## 模拟结果

W2 最新一轮回放前 15 分钟，每个引擎使用 512 GiB 主机缓存。另保留 W1 和 W2 的 20 分钟矩阵，以及 W1 的两个 15 分钟短窗。所有窗口只在开头预热 2 分钟。第 10 分钟不重置队列、缓存、路由状态或调度计时。模拟器采用 A100 实测拟合的 Frontier 原生预测，开启多条 Prefill 组批，不做查表插值。

| 实验 | 结果 | 文件 |
|---|---|---|
| [W1 0.8×](w1/report.md) · 880 次 | Cache × Cache 首字 P90 为 1.903 秒，逐 token P90 为 38.57 ms。10 次中有 1 次 GPU KV 超限。 | [矩阵](w1/matrices.csv) · [策略汇总](w1/summary.csv) · [单窗与双窗对照](w1/paired.csv) · [散点图](w1/w1-ttft-tpot-p90.png) |
| [W1 · 80% KV 前缀分组抽样](w1-kv80/report.md) · 8,800 次 | 88 个组合全部完成。Cache × Cache 的 TTFT P90 为 1.965 秒，TPOT P90 为 40.63 ms，100 次中有 14 次超限。 | [矩阵](w1-kv80/matrices.csv) · [逐样本](w1-kv80/by_sample.csv) · [GPU KV 超限图](w1-kv80/gpu-kv-over.png) · [散点图](w1-kv80/w1-ttft-tpot-p90.png) · [与缩放对比](w1-kv80/vs_rate.csv) |
| [W1 · DRAM 容量对比](w1-kv80-dram/report.md) · 949 次新增模拟 | 每引擎从 1 TiB 降至 512 GiB 后，7 个代表组合的两项 P90 排名均不变。Cache × Cache 的 TTFT P90 增加 2.01 ms，GPU KV 超限从 14 次增至 17 次。 | [配对统计](w1-kv80-dram/summary.csv) · [对比图](w1-kv80-dram/dram.png) · [复核](w1-kv80-dram/REPRODUCE.md) |
| [W1 · 512 GiB 短窗对比](w1-kv80-15min/report.md) · 1,498 次新增模拟 | 样本 0、种子 7 下，56 组依次回放并排空，原窗约 23.07 小时，前 15 分钟约 19.55 小时，后 15 分钟约 17.90 小时。 | [三窗排名](w1-kv80-15min/comparison.csv) · [耗时图](w1-kv80-15min/windows.png) · [复核](w1-kv80-15min/REPRODUCE.md) |
| [W2 · 15 分钟 · 512 GiB](w2-15min-512/report.md) · 8,000 次 | 整体 TTFT P90 最低的是 Length × Length（12.063 秒）。短请求由 Length × Dynamic 领先（0.155 秒），长请求由 Cache × Length 领先（17.952 秒）。 | [矩阵](w2-15min-512/matrices.md) · [排名](w2-15min-512/rankings.csv) · [散点图](w2-15min-512/w2-short-long-ttft-p90.png) |
| [W2 · 20 分钟 · 1/41](w2/report.md) · 8,000 次 | 固定 Dynamic，Length 相对 Cache 的短请求 TTFT P90 降低 93.34%，长请求增加 9.88%。两组合均未超限。 | [矩阵](w2/matrices.csv) · [分长度](w2/by_length.csv) · [单窗与双窗对照](w2/paired.csv) · [散点图](w2/w2-short-long-ttft-p90.png) |

W1 时间缩放保留全部 6,057 条请求，缩放后预热 150 秒，计分 5,449 条。W1 的 20 分钟前缀抽样保留原到达时刻，每份 4,846 条，计分 4,360 条。W2 的 20 分钟窗口保留历史 10 份分组样本，每份 3,403 条，计分 3,044 条。15 分钟窗口截取相同样本的前 15 分钟，每份计分 2,202 至 2,230 条。三份 20 分钟主矩阵共 17,680 次模拟，W2 的 15 分钟矩阵另有 8,000 次模拟，另计 DRAM 对照的 949 次新增模拟和 7 次基线复核。W1 的两个短窗各新增 749 次模拟与 7 次复核，共用 DRAM 对照中的 512 GiB 基线。之前两组合的 200 次抽样对照已包含在 8,800 次内。每次回放全程跟踪 GPU KV 峰值，含预热和排空。帕累托图只按延迟排名，不保证 GPU KV 可行。

对照表中的双窗基线与本次都开启了多条 Prefill 组批，W1 和 W2 分别有 6 和 7 个策略组合可以直接配对。上一级目录的历史全矩阵是单条 Prefill 结果。比较窗口设计时应使用 `w1/paired.csv` 或 `w2/paired.csv`。其中 `same` 按原计分请求复算分位数，`single` 计入原第二次预热的请求，`double` 为原双窗结果。

## 复核

从仓库根目录运行。下列命令仅使用随附汇总数据，不读取原始请求。

```bash
python -B -m tools.a100_report --single-window
python -B -m tools.a100_plot --single-window
python -B -m tools.a100_report --w1-kv80
python -B -m tools.a100_plot --w1-kv80
python -B -m unittest metrics.test_a100 metrics.test_a100_dram metrics.test_a100_windows
```

## 重跑 W1 与 W2

W1 前缀抽样已接入正式入口。按[分组抽样命令](../../../w1/README.md#按-kv-前缀分组抽样)可复现 10 份 80% 样本。已逐条核对 10 份样本的保留标记，均与归档一致。以下 W1 主实验继续使用时间缩放。

在具备原始日志、固定版本 Frontier 与拟合依赖的 Linux 服务器上按[运行环境说明](../../../simulator/README.md)准备数据。以下示例使用新输出目录。W2 取 grouped 结果，保持 6 个服务、10 份样本和每分区 128 个候选。复现独立双窗时另设输出位置，在两个入口加 `--windows 2`。单窗口和双窗口共用抽样分区与随机种子。W1 前缀抽样使用独立的输入和输出目录。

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

本次服务器分片运行还核对了匿名请求的调度抽签、Frontier 原生逐步耗时和活动 KV 峰值。公开的每次运行数据在 `w1/metrics.json`、`w1-kv80/metrics.json` 和 `w2/metrics.json`，不含请求内容及标识。展示时对数值做了舍入，坐标和矩阵保留原精度。

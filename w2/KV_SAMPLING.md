# W2 的长前缀分组抽样

按请求独立抽样容易丢失共享前缀的历史请求。为测量这种影响，[分组抽样脚本](kv.py)在相同的时间范围内分别回放[按请求抽样的对照组](README.md)和长前缀分组的实验组。两组只模拟 Prefill，共用计时表、缓存配置和调度策略。分组只使用原始前缀，不向请求添加内容。

默认沿用两个 10 分钟抽样分区，选好两段的样本后重建一个完整的前缀索引，连续回放 20 分钟，仅开头预热一次。第二段开头的 2 分钟保留原分层抽样配额，纳入计分。[A100 单窗口报告](../results/a100/single-window/w2/report.md) 使用 1/41。下文 1/20 复核命令显式指定 `--windows 2` 以重现历史双窗。

## 抽样规则

1. 在每个抽样分区分别按前 2 分钟和剩余 8 分钟，先用原 W2 的请求 ID 与抽样种子做确定性抽样，默认比例为 1/20。两组保留相同的短请求（≤ 2,048 token）和中等请求（2,049～32,767 token），以及每个阶段相同的长请求数。
2. 将分区内的所有长请求按前 128 个连续、完整且有序的 256-token 块分组。组可以横跨分区内两个阶段的边界。共享这段前缀只说明有复用机会，无法确认是不是同一会话。
3. 用抽样种子和分区编号生成随机组序，从头依次接纳满足两段剩余配额的整个组，单条组也参与。若整组无法填满，按组内时间顺序截取补齐，并记录截断数。原始时间戳和同刻顺序保持不变。
4. 默认每个分区生成 128 份候选。对各阶段的长请求，分别比较与全量长请求的分钟请求份额、分钟 token 份额、每 8,192 token 一档的长度分布和以 32,768 归一化的均长。以各项绝对差之和按阶段配额加权，取距离最小者。候选选择不读取实际命中、路由或延迟。它会影响流量形态，属于离线构造负载。
5. 每组独立回放 8 × 10 种策略与 10 个配对调度种子。抽样阶段的复用上限只用于核对输入。引擎在执行时按本地实际缓存重查，完整前缀在 Prefill 完成后发布。

## 本机复跑

在仓库根目录按 [W2 说明](README.md#使用本地-trace)准备本地 trace，按 [Frontier 说明](../simulator/frontier/README.md)准备计时表。`w2.kv` 直接读取计时表，不会自动拟合。原始请求和计时表均不随仓库分发。

### 主实验 · 6 个服务 × 每服务 2 个引擎

12 个 TP8 引擎共使用 96 张模拟 GPU。Length 路由将 1 个服务分给偏短请求，5 个服务分给偏长请求。以下命令使用 E3、10 份抽样和每份 10 个调度种子。示例起点对应北京时间 2026-05-12 09:00，连续回放两个 10 分钟窗口。使用其他 trace 时，请替换 `--start-ms` 或省略该选项以使用首条请求所在窗口。

```bash
python -m w2.kv --windows 2 --mode e3 --services 6 --start-ms 1778547600000 \
  --sample-denominator 20 --sample-seed 0 --samples 10 --candidates 128 --workers 4
python -m w2.kv_report --source artifacts/w2-kv/e3-96gpu --samples 10 \
  --output results/w2-kv/e3-96gpu
python -m w2.plot --results results/w2-kv/e3-96gpu/grouped/metrics.json \
  --output results/w2-kv/e3-96gpu/grouped
```

### 可选对照 · 9 个服务 × 每服务 2 个引擎

脚本默认使用 9 个服务，Length 路由仍保留 1 个偏短服务。下列命令用于复核原始 E3 和 Legacy 结果。请使用与主实验相同的窗口。只有输入、窗口和配置与历史实验相同时才使用 `--reference`，否则请移除该参数及其路径。核对范围为抽样种子 0 的按请求抽样结果。

```bash
python -m w2.kv --windows 2 --mode e3 --start-ms 1778547600000 --samples 10 --workers 4
python -m w2.kv --windows 2 --mode legacy --start-ms 1778547600000 --samples 1 --workers 4

python -m w2.kv_report --source artifacts/w2-kv/e3 --samples 10 \
  --reference results/revision/w2/e3/metrics.json --output results/w2-kv/e3
python -m w2.kv_report --source artifacts/w2-kv/legacy --samples 1 \
  --reference results/w2/metrics.json --output results/w2-kv/legacy
```

两种规模的 E3 报表生成后，运行 `python -m w2.kv_plot --root results/w2-kv` 绘制两个规模的 80 组策略热力图。观测参数和 `--mode` 沿用[模拟器定义](../simulator/README.md)。

## 如何核对

- `artifacts/w2-kv/<场景>/sample-N/` 保存选样核对数据和两臂逐次回放记录。两臂在相同窗口和配置下比较。
- `sampling.json` 记录原始与两组样本的长度、按秒负载、按分钟份额的总变差距离、前缀组及可复用 token。全历史上限用同一批抽中请求、窗口内所有更早到达的请求计算。样本内上限只使用更早到达且抽中的请求。
- `paired.md` 列出 80 行新旧对照。`comparison.csv` 含所有指标及差值，差值按分组减原方法计算。`by_sample.csv` 按抽样种子分别给出 10 个调度种子的均值。`control/`、`grouped/` 各有全矩阵和分长度报表。汇总前对每次回放分别合并两窗取分位数，再对各次回放等权平均。
- `blocking.md` 分开统计短请求准入前等待和准入后等待。后者与同一引擎已执行长 Prefill 的区间求交，所有计分短请求均进分母，含零等待。准入前最终执行引擎尚未确定，期间的时间重叠不能归因于该引擎。等待诊断保留预热长请求的影响和计分结束后才获得执行的短请求。
- 使用 `python -m unittest discover` 运行测试。抽样、阻塞分析和配对汇总测试使用合成输入，无需私有 trace。

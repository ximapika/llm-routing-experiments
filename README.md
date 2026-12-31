# LLM Routing Experiments

用 CPU 离散事件模拟比较调度策略。W1 和 W2 先选服务，再由服务内的调度器决定请求何时进入哪个引擎。W3 将 Prefill 和 Decode 拆分到两个独立的引擎池，分别选址，比较 KV 传输和生成尾延迟。

| 实验 | 回放范围 | 默认部署 | 策略矩阵 | 散点图横轴 / 纵轴 |
|---|---|---|---|---|
| [W1 多轮请求](w1/README.md) | Prefill 与 decode 共置 | 3 个服务 × 4 个 TP8 引擎 | 8 × 11，56 组参与排名 | P90 TTFT / P90 TPOT |
| [W2 长短输入](w2/README.md) | 仅 prefill 池 | 9 个服务 × 2 个 TP8 引擎 | 8 × 10，36 组参与排名 | 短请求 / 长请求的 P90 TTFT |
| [W3 分离式推理](results/a100/w3/5p3d-kv36-dlength32/report.md) | Prefill、KV 交接与 Decode | 5P + 3D，每引擎 TP8 | 8 × 8，论文版 8 × 9，按共享前缀抽样 36% | P90 TTFT / P99 TPOT |

仓库提供模拟器、按调度种子汇总的实验结果、绘图脚本和 A100 的 Frontier 实测拟合数据。原始请求、用户与会话标识、前缀哈希和整步计时表均不随仓库分发。示例可以在没有 GPU 和模型权重的机器上运行。

W1 和 W2 可通过 [多请求 Prefill 组批](simulator/README.md#多请求-prefill-组批) 模拟同一个引擎在一步内处理多条输入。当前默认连续回放 20 分钟，开头预热一次。历史双窗口结果保留原有配置。

## W1 · A100 真机实测

[56 组实测与模拟对照](results/a100/single-window/w1-real-machine/README.md) · [策略矩阵](results/a100/single-window/w1-real-machine/w1-p90-matrix.pdf) · [散点图](results/a100/single-window/w1-real-machine/w1-ttft-tpot-p90.pdf) · [汇总 CSV](results/a100/single-window/w1-real-machine/summary.csv) · [运行说明](real-machine/README.md)

12 台 A100 服务器按原速回放同一份 15 分钟样本，每个策略组合计一次完整实测。Cache × Cache 的 TTFT P90 为 2.047 秒，TPOT P90 为 34.09 ms/token，均为本次实测最低。模拟与实测的两两排序一致率分别为 93.6% 和 94.2%。

## A100 原生模拟结果

[W3 · 5P + 3D，36% 共享前缀抽样，Decode Length 32K、0% 扩展](results/a100/w3/5p3d-kv36-dlength32/report.md) · [抽样说明](w3/README.md) · [论文版 PDF](results/a100/w3/5p3d-kv36-dlength32/latency-sigcomm.pdf) · [论文版 PNG](results/a100/w3/5p3d-kv36-dlength32/latency-sigcomm.png) · [原版延迟矩阵](results/a100/w3/5p3d-kv36-dlength32/latency.png) · [散点图](results/a100/w3/5p3d-kv36-dlength32/pareto.png) · [复用率](results/a100/w3/5p3d-kv36-dlength32/reuse.png) · [复核方法](results/a100/w3/5p3d-kv36-dlength32/REPRODUCE.md)

[单窗口重测总览](results/a100/single-window/README.md) · [W1 80% 前缀抽样全矩阵](results/a100/single-window/w1-kv80/report.md) · [W1 DRAM 容量对比](results/a100/single-window/w1-kv80-dram/report.md) · [W1 512 GiB 短窗对比](results/a100/single-window/w1-kv80-15min/report.md) · [W1 0.8× 缩放](results/a100/single-window/w1/report.md) · [W2 固定 1/41 样本](results/a100/single-window/w2/report.md)

W1 可以用 `--sample-fraction 0.8` [按 KV 前缀抽取 80% 的请求](w1/README.md#按-kv-前缀分组抽样)，保留原始到达时间。`--rate 0.8` 则保留所有请求并拉长到达间隔。两个参数互斥。

[历史双窗口结果](results/a100/README.md) · [实测数据和重新拟合](simulator/frontier/profiles/a100/README.md)

两组均模拟 12 个 Qwen3-235B-A22B BF16 TP8 引擎，共 96 张 A100。使用实测拟合的 Frontier 原生逐步预测。下表为历史双窗口、单条 Prefill 的选定负载。

| 实验和负载 | 模拟结果 | 图表 |
|---|---|---|
| [W1 · 0.8× 到达速率](results/a100/w1/report.md) | Cache × Cache 的 TTFT、TPOT 两项 P90 最低，但有 2/20 个窗口超过 GPU KV 实测容量。 | [散点图](results/a100/w1/w1-ttft-tpot-p90.png) · [矩阵](results/a100/w1/matrices.csv) |
| [W2 · 1/41 分组抽样](results/a100/w2/report.md) | 6 个服务各 2 个引擎。固定 Dynamic，从 Cache 切换至 Length，短请求首字 P90 降低 86.50%，长请求增加 5.07%。 | [散点图](results/a100/w2/w2-short-long-ttft-p90.png) · [矩阵](results/a100/w2/matrices.csv) |

## 仓库结构

| 目录 | 内容 |
|---|---|
| [simulator/](simulator/README.md) | 离散事件回放、KV 缓存、[Frontier 计时](simulator/frontier/README.md)和 prefill 内核 |
| [simulator/policies/service/](simulator/policies/service/) | 8 种服务路由的 Python 与 C++ 实现 |
| [simulator/policies/engine/](simulator/policies/engine/) | 引擎选址、排队、准入和工作窃取 |
| [w1/](w1/README.md) 与 [w2/](w2/README.md) | 各自的日志解析、实验配置、运行入口和绘图命令 |
| [metrics/](metrics/) | 跨种子聚合、指标矩阵、可比策略筛选和帕累托散点图 |
| [tools/](tools/) | 合成示例、本地日志发现和运行工具 |
| [results/](results/) | 已核对的实验指标、表格和图片 |

[使用本地 trace](#使用本地-trace) · [运行合成示例](#快速验证) · [只重画图表](#从公开结果重画散点图)

## 分支复验

[W1、W2 复验报告](results/revision/README.md)将原始结果与四组修订结果对照。在前缀估计和每秒采样同时启用时，W1 整体 P90 TTFT 最低的是 Cache × Cache（1.439 秒），W2 是 BinPack × Batch（9.923 秒）。两组领先策略的顺序都对采样周期敏感。

下方保留原始实验结果。运行入口仍默认使用 `legacy`，用 `--mode all` 可重跑四种观测设置。具体规则与参数见[模拟器说明](simulator/README.md#策略修订和观测模式)。

## 实验结果

以下结果来自两组真实流量的模拟回放。两组共用 Qwen3-235B-A22B、H200、TP8 的单引擎计时模型，每个策略组合取 10 个配对种子的均值。策略名按「服务路由 × 引擎调度」排列。散点越靠左下越好，橙色菱形表示帕累托最优组合。左图展示全部可比策略，右图放大低延迟区域。

### W1 · 多轮请求

**Cache × Cache 的首 token 延迟最低。** 相比 Weighted × Fixed，P90 TTFT 从 3.076 秒降至 1.128 秒，P90 TPOT 从 187.32 降至 127.23 ms/token。KV 复用率从 46.45% 升至 79.68%，但联合 SLO 达标率从 6.68% 降至 3.96%。

![W1 的 56 个可比策略，横轴为 P90 TTFT，纵轴为 P90 TPOT](results/w1/w1-ttft-tpot-p90.png)

[结果解读](w1/README.md#实验结果) · [完整矩阵](results/w1/report.md) · [汇总 CSV](results/w1/summary.csv) · [图中坐标](results/w1/latency_p90.csv) · [矢量 PDF](results/w1/w1-ttft-tpot-p90.pdf)

### W2 · 长短输入混合

**Cache × Dynamic 的整体和长请求 P90 TTFT 最低，分别为 8.836 秒和 11.414 秒。** 若更关注短请求，Length × Dynamic 将短请求 P90 从 3.472 秒降至 0.286 秒，代价是长请求 P90 增至 12.340 秒。W2 仅计时至 prefill 完成。

![W2 的 36 个可比策略，横轴为短请求 P90 TTFT，纵轴为长请求 P90 TTFT](results/w2/w2-short-long-ttft-p90.png)

[输入长度分布与结果解读](w2/README.md#实验结果) · [完整矩阵](results/w2/report.md) · [汇总 CSV](results/w2/summary.csv) · [分长度 CSV](results/w2/by_length.csv) · [图中坐标](results/w2/latency_p90.csv) · [矢量 PDF](results/w2/w2-short-long-ttft-p90.pdf)

## 从公开结果重画散点图

安装 `requirements.txt` 后，在仓库根目录运行以下命令。每个 `metrics.json` 只保留策略、种子、计时模型版本和聚合指标。重画散点图和生成矩阵无需请求日志、C++ 编译器或 Frontier 子模块。

```bash
for w in w1 w2; do
  python -m metrics.report --results "results/$w/metrics.json" --output "artifacts/replot/$w"
  python -m "$w.plot" --results "results/$w/metrics.json" --output "artifacts/replot/$w"
done
```

输出包括矩阵报告、汇总 CSV、600 dpi PNG、矢量 PDF 和坐标。W2 输入密度图另由 `w2.analyze` 根据请求长度生成，公开的分箱计数只能用于核对区间占比。

## 快速验证

建议在 Linux 或 macOS 上使用 Python 3.10 或 3.11 和支持 C++17 的编译器。默认使用 `c++`，也可通过 `CXX` 指定编译器路径。以下命令从仓库根目录执行。

```bash
git clone https://github.com/ximapika/llm-routing-experiments.git
cd llm-routing-experiments
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m tools.demo --run --workers 2
```

最后一条命令在 `artifacts/demo/` 下生成两份合成输入和一套示意计时表，依次执行两组完整策略矩阵、W2 输入分析和绘图。示例降低了回放时长，W2 使用全部合成请求。它适合验证环境和文件格式，耗时数值没有实测意义。

| 想查看的内容 | 生成位置 |
|---|---|
| 分组矩阵与未舍入均值 | `artifacts/demo/{w1,w2}/report.md`、`summary.csv` |
| W1 首 token 与逐 token 延迟 | `artifacts/demo/w1/w1-ttft-tpot-p90.png` |
| W2 长短请求首 token 延迟 | `artifacts/demo/w2/w2-short-long-ttft-p90.png` |
| W2 输入分布与前缀复用分析 | `artifacts/demo/w2/input_length_density.png`、`length_distribution.csv`、`locality.json` |

散点图中部分策略坐标重合，具体数值可查阅各自的 `latency_p90.csv`。

## 使用本地 trace

将每个实验的一份日志或指向该文件的符号链接放在对应的 `w1/trace/` 或 `w2/trace/` 下。每个目录只放一个输入文件，支持按行存放的 JSON 及 gzip 压缩格式。也可以用 `--trace` 直接指定仓库外的文件。原始格式和标准化格式见 [W1 输入规范](w1/README.md#输入) 和 [W2 输入规范](w2/README.md#数据与抽样)。

在仓库根目录执行以下命令。第一次拟合需要初始化 Frontier 并安装 CPU 拟合依赖。已有三张正式计时表时，把它们放到 `artifacts/timing/` 即可跳过这两步。

```bash
python -m pip install -r requirements.txt
git submodule update --init third_party/Frontier
python -m pip install -r simulator/frontier/requirements.txt

python -m w1
python -m w2
```

两个入口可独立运行。首次运行时如果默认目录没有计时表，会在 CPU 上生成，后续两组共用。默认从首条日志所在的 10 分钟分区起点开始，连续回放 20 分钟。仅前 2 分钟预热，中点保留队列、缓存和调度状态。W2 保留原来的分段抽样，再合并到同一时间轴。指定 `--windows 2` 可复现两段各自预热的旧设置。可用 `--start-ms` 指定起点，或用 `--timing-dir` 指定已有计时表目录。W2 会先分析输入长度及前缀复用，再用同一份 5% 样本执行模拟。

结果写入 `artifacts/w1/` 或 `artifacts/w2/`，包括 `results.json`、`report.md`、CSV 和散点图。重复运行会更新同名文件，比较不同设置时请用 `--output` 分开保存。Git 忽略两个 trace 目录中的输入以及本地 `artifacts/`。公开的 `results/` 只存放经过筛选的汇总文件。

[生成器](simulator/frontier/README.md) 在 CPU 上拟合基于 Vidur 的 [Frontier](https://github.com/NetX-lab/Frontier)，把公开的 H200 算子测量转换成 Qwen3-235B-A22B、BF16、TP8 的预测表，写入 `artifacts/timing/`。每步最多 8,192 个 token，长输入分块执行。公开 attention 测量上限为 4,096 token，更长的上下文与历史 KV 依赖外推。每个引擎将 1 TiB DRAM 视为 HBM 的直接扩展，忽略跨层传输开销。模型输出用于比较策略，绝对延迟还需要真机校验。

## 如何读结果

- 各组合共享请求与 10 个配对调度种子。每个种子先汇集全部计分请求再算分位数，最后对各个种子的指标取算术平均。延迟按到达时间计分并跟踪至排空，吞吐按计分区间内的完成量计算。
- `report.md` 按延迟、吞吐、效率分组，★ 标示最优，粗体标示前三名（含并列），† 标示未参与排名。GPU 利用率和 MFU 是模型估计，标星只代表数值最高。
- W2 的 TTFT 截止到 prefill 结束，未模拟 KV 交接和 decode。W1 的 TTFT、TPOT 与 W2 的代理指标应分开解读。

## 测试

以下命令用合成请求校验调度、缓存和计分，并根据 `results/` 中的汇总指标核对矩阵与图中坐标。测试无需私有数据或 Frontier 子模块。

```bash
python -m unittest discover -v
```

本项目使用 [MIT 许可](LICENSE)。Frontier 作为固定提交的 Git 子模块引用，遵循其[上游许可](https://github.com/NetX-lab/Frontier/blob/6bf5e3412b0af26a3df3b78947fc60a70b3db8b2/LICENSE)。

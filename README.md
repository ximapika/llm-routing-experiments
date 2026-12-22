# LLM Routing Experiments

用 CPU 离散事件模拟比较两层调度策略。每个请求先选择服务，再由服务内的调度器决定请求何时进入哪个引擎。两组实验共享相同的单引擎计时模型，分别关注多轮前缀复用和长短请求排队。

| 实验 | 回放范围 | 默认部署 | 策略矩阵 | 散点图横轴 / 纵轴 |
|---|---|---|---|---|
| [W1 多轮请求](w1/README.md) | Prefill 与 decode 共置 | 3 个服务 × 4 个 TP8 引擎 | 8 × 11，56 组参与排名 | P90 TTFT / P90 TPOT |
| [W2 长短输入](w2/README.md) | 仅 prefill 池 | 9 个服务 × 2 个 TP8 引擎 | 8 × 10，36 组参与排名 | 短请求 / 长请求的 P90 TTFT |

仓库提供模拟器、按调度种子汇总的实验结果和绘图脚本。原始请求、用户与会话标识、前缀哈希和计时表均不随仓库分发。示例可以在没有 GPU 和模型权重的机器上运行。

## 实验结果

以下结果来自两组真实流量的模拟回放。两组共用 Qwen3-235B-A22B、H200、TP8 的单引擎计时模型，每个策略组合取 10 个配对种子的均值。策略名按「服务路由 × 引擎调度」排列。散点越靠左下越好，橙色菱形表示帕累托最优组合。左图展示全部可比策略，右图放大低延迟区域。

### W1 · 多轮请求

**Cache × Cache 的首 token 延迟最低。** 相比 Weighted × Fixed，P90 TTFT 从 3.076 秒降至 1.128 秒，P90 TPOT 从 187.32 降至 127.23 ms/token。KV 复用率从 46.45% 升至 79.68%，但联合 SLO 达标率从 6.68% 降至 3.96%。

![W1 的 56 个可比策略，横轴为 P90 TTFT，纵轴为 P90 TPOT](published/w1/w1-ttft-tpot-p90.png)

[结果解读](w1/README.md#实验结果) · [完整矩阵](published/w1/report.md) · [汇总 CSV](published/w1/summary.csv) · [图中坐标](published/w1/latency_p90.csv) · [矢量 PDF](published/w1/w1-ttft-tpot-p90.pdf)

### W2 · 长短输入混合

**Cache × Dynamic 的整体和长请求 P90 TTFT 最低，分别为 8.836 秒和 11.414 秒。** 若更关注短请求，Length × Dynamic 将短请求 P90 从 3.472 秒降至 0.286 秒，代价是长请求 P90 增至 12.340 秒。W2 仅计时至 prefill 完成。

![W2 的 36 个可比策略，横轴为短请求 P90 TTFT，纵轴为长请求 P90 TTFT](published/w2/w2-short-long-ttft-p90.png)

[输入长度分布与结果解读](w2/README.md#实验结果) · [完整矩阵](published/w2/report.md) · [汇总 CSV](published/w2/summary.csv) · [分长度 CSV](published/w2/by_length.csv) · [图中坐标](published/w2/latency_p90.csv) · [矢量 PDF](published/w2/w2-short-long-ttft-p90.pdf)

## 从公开结果重画散点图

安装 `requirements.txt` 后，在仓库根目录运行以下命令。每个 `metrics.json` 只保留策略、种子、计时模型版本和聚合指标。重画散点图和生成矩阵无需请求日志、C++ 编译器或 Frontier 子模块。

```bash
for w in w1 w2; do
  python -m common.report --results "published/$w/metrics.json" --output "artifacts/replot/$w"
  python -m "$w.plot" --results "published/$w/metrics.json" --output "artifacts/replot/$w"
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
python -m common.demo --run --workers 2
```

最后一条命令在 `artifacts/demo/` 下生成两份合成输入和一套示意计时表，依次执行两组完整策略矩阵、W2 输入分析和绘图。示例降低了回放时长，W2 使用全部合成请求。它适合验证环境和文件格式，耗时数值没有实测意义。

| 想查看的内容 | 生成位置 |
|---|---|
| 分组矩阵与未舍入均值 | `artifacts/demo/{w1,w2}/report.md`、`summary.csv` |
| W1 首 token 与逐 token 延迟 | `artifacts/demo/w1/w1-ttft-tpot-p90.png` |
| W2 长短请求首 token 延迟 | `artifacts/demo/w2/w2-short-long-ttft-p90.png` |
| W2 输入分布与前缀复用分析 | `artifacts/demo/w2/input_length_density.png`、`length_distribution.csv`、`locality.json` |

散点图中部分策略坐标重合，具体数值可查阅各自的 `latency_p90.csv`。

## 使用自己的请求

1. 按 [W1 输入规范](w1/README.md#输入) 或 [W2 输入规范](w2/README.md#数据与抽样) 将请求整理成 JSONL 或 gzip 压缩的 JSONL。保留真实的到达间隔和前缀关系。W1 需要输出长度，W2 只需要输入。建议使用本地匿名标识，并将文件放在被 Git 忽略的 `data/` 目录。
2. 按下列命令生成正式计时表。只做 W2 长度和历史前缀分析时，可以跳过这一步。
3. 在各实验 README 的分步命令中换用本地文件、起始毫秒时间、计时目录和新的输出目录。正式设置默认取连续两个 10 分钟窗口，每窗独立冷启动，预热 2 分钟。W2 默认按窗口和预热阶段分层抽取 5% 的请求。
4. `results.json` 记录配置、计时表版本和各调度种子的指标。已有该文件时，可直接执行 `python -m common.report` 和对应的 `python -m w1.plot` 或 `python -m w2.plot`，无需重新读取请求。

```bash
git submodule update --init third_party/Frontier
python -m pip install -r frontier/requirements.txt
python -m frontier.export
```

[生成器](frontier/README.md) 在 CPU 上拟合基于 Vidur 的 [Frontier](https://github.com/NetX-lab/Frontier)，把公开的 H200 算子测量转换成 Qwen3-235B-A22B、BF16、TP8 的预测表，写入 `artifacts/timing/`。每步最多 8,192 个 token，长输入分块执行。公开 attention 测量上限为 4,096 token，更长的上下文与历史 KV 依赖外推。每个引擎将 1 TiB DRAM 视为 HBM 的直接扩展，忽略跨层传输开销。模型输出用于比较策略，绝对延迟还需要真机校验。

## 如何读结果

- 各组合共享请求与 10 个配对调度种子。每个种子先合并两窗内的请求再算分位数，最后对各个种子的指标取算术平均。延迟按到达时间计分并跟踪至排空，吞吐按计分区间内的完成量计算。
- `report.md` 按延迟、吞吐、效率分组，★ 标示最优，粗体标示前三名（含并列），† 标示未参与排名。GPU 利用率和 MFU 是模型估计，标星只代表数值最高。
- W2 的 TTFT 截止到 prefill 结束，未模拟 KV 交接和 decode。W1 的 TTFT、TPOT 与 W2 的代理指标应分开解读。

## 代码与测试

`common/` 提供计时表插值、KV 页管理、路由、队列和报告工具。`w1/` 和 `w2/` 分别提供输入解析、回放、测试和绘图。W2 使用独立的 C++17 prefill 内核，`w2/analyze.py` 可以单独分析请求。运行以下命令检查输入边界、缓存、策略和计分逻辑。

```bash
python -m unittest discover -v
```

本项目使用 [MIT 许可](LICENSE)。Frontier 作为固定提交的 Git 子模块引用，遵循其[上游许可](https://github.com/NetX-lab/Frontier/blob/6bf5e3412b0af26a3df3b78947fc60a70b3db8b2/LICENSE)。

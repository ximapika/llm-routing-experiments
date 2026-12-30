# W3 抽样与配对回放复核

## 结果复核

在本文件所在目录运行。发布目录为 `llm-routing-experiments/results/a100/w3/kv35/`，工作区归档为 `outputs/a100-w3-plusB-kv35-20261230/`。本地汇总使用 Python 3.9.6，绘图使用 Python 3.10.20 和 Matplotlib 3.10.9。论文图优先 Times New Roman，字体回退或渲染后端不同可能导致图像字节变化。

```bash
shasum -a 256 -c SHA256SUMS
python3 -B analyze.py
python3 -B report.py
python3 -B plot_sampling.py
python3 -B plot_matrices.py
python3 -B pareto.py
```

- `runs.csv` 每行对应一次回放，保留计算图表和矩阵所需的逐次指标。键为 sample、seed、P、D、np、nd。sample 取 0 到 9，seed 取 7、17、…、97。np、nd 为 P、D 的引擎数，P、D 为策略名。
- `by_sample.csv` 对每个样本内的十个种子求均值。`summary.csv` 每行对应一组配比和策略，共 128 行。seeds 表示行内合并的回放数，samples 和 routing_seeds 分列两层重复次数。分位数按请求取最近秩，然后按回放等权平均。ttft90 单位为秒，p99_ms 为 ms/token。p_hit、d_hit 取 0 到 1，后缀 _pct 表示百分数。
- `kv_max` 为整个组内单引擎观测到的最大活跃与预留 KV token 数，kv_over 统计任一侧峰值严格超过 322,816 的回放数。d_bound 按在途请求独占完整上下文估算，可能重复计算共享页，未用于超限判定。
- `comparison.csv` 中 sample 为 35% 抽样，speed 为全量降速。delta_7p_minus_6p 为新版同样本均值之差。lower_runs_7p 计配对的 100 次回放，lower_samples_7p 则按样本先取种子均值再计 10 份样本。旧版每格共 10 次，比较 kv_over 时须使用各自分母。旧版来源为上级目录和其 7p5d 子目录的 source.json 与 summary.csv。工作区归档读取相邻的两份降速版目录。
- `sampling.json` 记录分组统计、流量偏差、样本摘要、等配额逐条抽样对照。每份样本的摘要是原窗口从零开始的入选序号按原顺序以英文逗号连接后计算的 SHA-256。无原始请求和逐页轨迹。用正式入口 `python3 -B -m w3.sample` 可在持有匿名包的环境中复核，详见仓库 `w3/README.md`。对照组未运行模拟器。

## 服务器重新模拟

前一节只用本目录及相邻目录的汇总文件。完整重跑需要本地持有的匿名输入包、冻结的 W3 模拟器源码和原有 Python 环境；这些都不随本快照分发。`source.json` 只记录整窗时长、分片汇总和文件级指纹，不含原始窗口时间或源名称。

在获授权的 CPU 主机上，将下面用到的目录和文件变量设为本地绝对路径：`W3_RUN_ROOT` 是可写的运行根目录，`W3_SNAPSHOT_DIR` 是冻结脚本及校验清单所在目录，`W3_SOURCE_DIR` 是该快照对应的源码目录，`W3_INPUT_BUNDLE` 是本地匿名输入包，`W3_RUNTIME_ENV` 是可信的 Python 环境初始化脚本。可通过 `W3_WORKERS` 下调并发数。

```bash
set -eu
umask 077
base="${W3_SNAPSHOT_DIR:?set W3_SNAPSHOT_DIR}"
src="${W3_SOURCE_DIR:?set W3_SOURCE_DIR}"
input="${W3_INPUT_BUNDLE:?set W3_INPUT_BUNDLE}"
env="${W3_RUNTIME_ENV:?set W3_RUNTIME_ENV}"
work=$(mktemp -d "${W3_RUN_ROOT:?set W3_RUN_ROOT}/w3-plusB-kv35-repeat.XXXXXXXX")
cd "$work"
ln -s "$src" src
ln -s "$input" w3.json.gz
cp "$base"/{driver.py,matrix_plus.py,plan.py,run_w3.py,tail_metrics.py,w3_pack.py,kv_sample.py,prepare.py,launch.sh,SOURCES.sha256,inputs.sha256} .
cmp src/SOURCES.sha256 SOURCES.sha256
export CUDA_VISIBLE_DEVICES="" LLM_ROUTING_GPU_KV_TOKENS=322816 LLM_ROUTING_HBM_MIB=81920
source "$env"
python -B plan.py
PYTHONPATH=src python -B prepare.py
sha256sum -c inputs.sha256
bash launch.sh full full.json "${W3_WORKERS:-128}" > full.log 2>&1
tail -2 full.log
```

首次运行先用完整窗口建立确定性样本，再在模拟进程中重新生成并比对。全程保留匿名请求的原序号和每个种子的抽签。每次回放重新建立空的缓存和调度状态。A100 原生预测器检查 175 个单请求和 48 个多请求形状。逐步预测按相同输入形状复用，没有整步插值。

工作区归档保存服务器原始文件 `full/runs.csv`、运行计划、日志、预测器检查和复现实验入口。运行 `python3 -B verify_raw.py` 可重新校验输入及原始输出摘要、流量计数、传输公式、调度种子覆盖和逐次峰值，生成供分析的排序版 `runs.csv`。并行任务完成顺序可能变化，需要按键比较排序版。随后执行本页第一节的分析与绘图命令。

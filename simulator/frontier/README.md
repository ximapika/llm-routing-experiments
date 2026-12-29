# 单引擎计时

## A100 原生预测

[A100-SXM4-80GB 实测数据与拟合入口](profiles/a100/README.md)用于 [W1 0.8× 和 W2 1/41](../../results/a100/README.md)。数据包含算子、长上下文 attention、TP8 通信、CPU 开销和专家路由测量。纯 Decode 使用 CUDA Graph，包含 Prefill 的步骤使用 eager。每一步直接调用原生预测器，不生成整步计时表。

从仓库根目录执行 `python -B simulator/frontier/profiles/a100/refit.py --verify` 可仅用标准库核对数据。需要重拟合时，使用固定版本的 Frontier 源码和本目录的依赖，按上述拟合入口操作。复用此配置时，在导入模拟器前设置 `LLM_ROUTING_HBM_MIB=81920` 和 `LLM_ROUTING_GPU_KV_TOKENS=322816`，并将 E3 的每引擎软准入阈值设为 322,816 tokens。以 `NativeTiming(predict, gpu="A100")` 接入时，MFU 按每卡 312 TFLOP/s 的稠密 BF16 峰值计算。

## 多请求 Prefill 计时

将回放配置的 `multi_prefill` 设为 `True` 后，同一个引擎可在一步内处理多段 Prefill。A100 的 `refit.make_timing()` 已提供所需接口。若已有完成拟合与路由配置的 A100 或 H20 预测器，可用 `NativeTiming.from_frontier(pred, gpu="A100", predict=scalar)` 接入，按实际设备指定 `gpu`。`scalar` 是原有单条 Prefill、混合一步或纯 Decode 预测函数，省略时使用 Frontier 全层预测。

```python
clock = timing.new_clock()
wall_ms, device_ms = clock.predict_batch(
    ((1024, 4096), (512, 0)), contexts=(8192, 16384), idle=False
)
```

此步包括两条 Prefill 和两条 Decode。每个 Prefill 分别传入本步新增 token 数和已有 KV 长度，Decode 传入各自的 KV 长度。总预算为 8,192 个新 token 和 32 条序列，每条 Decode 占 1 个 token。预测器按独立请求构造一个 Frontier Batch，计算一次前向及 CPU 开销。长度为 1 的 Prefill 仍保留 Prefill 标记。

A100 训练包的 CUDA Event `attention_combined.csv` 中，2 条与 3 条 Prefill 的混合批次各有 9,996 行，Prefill 的已有 KV 长度均为零。多条带缓存前缀、纯多条 Prefill 和 4 条以上 Prefill 的预测依赖模型泛化，端到端误差仍需真机验证。

复现历史串行结果时保留 `multi_prefill=False`。旧式单条计时表和仅有标量函数的 `NativeTiming` 不支持多条 Prefill 联合计时。

## H20 原生回放

本轮 W1、W2、W3 在 h20-0 使用工作区 `outputs/h20-pressure-20261228/native/` 下的回放器。复现配置见该目录上一级的 `REPRODUCE.md`。先拟合冻结的 Frontier 预测器，再把 `NativeTiming(predict)` 传给模拟器。新入口不生成或读取整步计时网格。旧式命令仍用于复现历史结果。

- 每次调用 `predict(q, c, contexts, idle)` 返回同一步的墙钟时长和设备时长，均为毫秒。q 是新增 Prefill 长度，c 是已有前缀 KV，contexts 为逐请求 Decode KV 长度。纯 Decode 每轮只前进一个 token。
- 纯 Decode 使用 vLLM FULL_DECODE_ONLY，按实际捕获宽度处理填充。含 Prefill 的步采用 eager。W2 的 C++ 内核通过回调取得一次联合预测，异常会传回 Python。
- 原生模型仍有自己的算子特征、精确测量命中和通信曲线。全图 Decode 的 7 个 TP 载荷均已实测。缺少对应载荷实测值的 eager 通信使用 Frontier 内置曲线。

## 历史计时表

在仓库根目录使用 Python 3.10 或 3.11。首次运行先初始化子模块并安装依赖。默认导出使用 CPU 和 Frontier 自带的 H200 公开算子测量，无需 GPU、请求日志或模型权重。

```bash
git submodule update --init third_party/Frontier
python -m pip install -r simulator/frontier/requirements.txt
python -m simulator.frontier.export --source third_party/Frontier --output artifacts/timing
```

两个路径均可省略，默认值如上。生成器检查子模块提交，在临时目录拟合预测器，通过插值与表间一致性检查后替换输出目录中的三张表。没有 Git 元数据的源码快照无法验证提交，请自行确认版本。

| 文件 | 计时内容（毫秒） |
|---|---|
| `frontier_grid.json` | 纯 prefill 和纯 decode 的整步耗时，计入主机开销与启动等待 |
| `frontier_device_grid.json` | 同批次的设备耗时，包含 TP 通信的解析估计 |
| `frontier_mixed_grid.json` | 一段 prefill 与 1–31 条 decode 同步执行的整步和设备耗时 |

固定 Qwen3-235B-A22B、TP8、PP1、EP1，采用均衡专家路由和 vLLM V1。每步最多 8,192 token。混合表最后一个 prefill 节点表示填满剩余预算。公开 attention 测量的上下文上限为 4,096 token，长上下文及带历史 KV 的 prefill 依赖模型外推。300 个混合批次的检查衡量插值相对 Frontier 原生预测的误差，无法衡量相对真机的误差。

## 从 H20 实测数据拟合

先在 H20 上使用同版本 Frontier 的 vLLM v0.10.2 采集器生成 BF16 数据，保留每个目录的 `current.*` 指针、`generations/`、清单与溯源文件。将整组采集输出复制到本机后即可用 CPU 拟合。下面的两个路径分别指向原始采集目录和独立的计时表目录。

```bash
python -m simulator.frontier.export --source third_party/Frontier \
  --h20-profiles ../outputs/h20-20261228/raw/profiles \
  --output ../outputs/h20-20261228/timing
```

- `cuda_event/compute/h20/Qwen3-235B-A22B/` 与 `record_function/compute/h20/Qwen3-235B-A22B/` 分别存放 attention、linear_op、moe 的测量。两种方法分别发布，attention 选用含混合批次的 `attention_combined` 表。
- 采集目录内另需各一份 `current.cpu_overhead` 和 `current.kernel_gap`。前者由 `vllm_cpu_probe` 从 H20 TP8 主机日志生成 `cpu_overheads.csv`，需含 forward launch。后者的 `kernel_gap.csv` 需含 eager 和 cuda_graph 两行。回放关闭 decode CUDA Graph，采用 eager 行。
- 拟合使用 Frontier 原生 H20 和 H20_DGX 配置。设备路径使用 kernel-only 测量，主机发射路径使用 CPU probe，TP 通信保持解析估计。原生校验锁定本次读取的 8 份输入，缺失、混用其他硬件或版本不匹配时停止。
- 三张表的 `profile_inputs` 记录各输入的相对路径、generation、SHA-256、实测行数和运行环境。`measured_attention_max_len` 取两张 attention 表的实测配置上限。导出时对 300 个混合批次逐一比较整步和设备耗时，任一相对误差超过 5% 即停止发布。`frontier_validation.json` 包含三表摘要及逐点校验结果。

### H20 查表方式

H20 的 MoE 分组矩阵乘法在分块边界有明显跳变。导出器为 1–8,192 的每一个整数 token 总数计算原生纯 Prefill 设备时间，作为设备耗时基值。混合表对同一总数下的设备时间差做插值。主机开销使用 Frontier 已拟合的随机森林，对每个整数长度及解码批量批量求值，并保留原始表精确命中的记录。相同的连续预测值以区间存储。整步耗时为主机其他开销加上设备时间与发射加排空时间中的较大值。导出时与原生稀疏节点逐项核对。

混合表请通过 FrontierTime.mixed_ms 读取。直接对 ms 字段作线性插值会丢失上述整数跳变。纯 Decode 按 batch 和总 KV 读表，仅当覆盖区段的整步时间严格相同且无调度事件时合并执行。H200 原表保持不变。若需单进程导出，设置 FRONTIER_TABLE_WORKERS=1。

上游 [NetX-lab/Frontier](https://github.com/NetX-lab/Frontier/tree/6bf5e3412b0af26a3df3b78947fc60a70b3db8b2) 采用 [MIT 许可](https://github.com/NetX-lab/Frontier/blob/6bf5e3412b0af26a3df3b78947fc60a70b3db8b2/LICENSE)，版权归 Frontier contributors 所有。本目录仅提供生成工具，计时表由本地生成。

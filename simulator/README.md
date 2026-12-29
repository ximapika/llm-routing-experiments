# 模拟器

每个请求先由服务路由选定一个 service，再由服务内的调度器决定进入哪个队列、何时分配给哪个 engine。W1 同时模拟 prefill 和 decode，W2 只模拟 prefill。两者共用策略名称、单引擎计时接口和缓存容量设置。

H20 新实验用 `frontier.native.NativeTiming` 按调度步直接预测。纯 Decode 用 CUDA Graph，含 Prefill 的步骤走 eager。整套 96 卡模拟和拟合入口在工作区的 `outputs/h20-pressure-20261228/native/replay.sh`。项目早期命令仍支持归档表，复现新结果请使用上述入口。

## 多请求 Prefill 组批

在 W1、W2 和 W2 分组抽样入口上使用 `--multi-prefill --a100-fit-work 新目录`。不传 `--multi-prefill` 时，每个引擎每步至多处理一条 Prefill，便于与旧实验对照。两种模式均可使用同一份 [A100 原生拟合数据](frontier/profiles/a100/README.md)。这项开关控制引擎内部执行，独立于服务路由和引擎选址策略，包括名为 Multi 或 Batch 的策略。

- 按 [vLLM 0.10.2 V1 调度器](https://github.com/vllm-project/vllm/blob/v0.10.2/vllm/v1/core/sched/scheduler.py) 的运行中请求优先、按剩余预算拉取新请求的方式实现。W1 先给活跃 Decode 各留一个 token，再续算上一轮未完成的 Prefill，随后按引擎准入顺序装入更多请求。W2 只调度 Prefill。每步最多 8,192 个新 token、32 条序列，且受原有准入限制约束，默认最多 4 条待处理 Prefill。不会为了凑批推迟启动。
- 已调度的完整前缀块可供同批后续请求复用，参考 [vLLM KV 分配与缓存登记](https://github.com/vllm-project/vllm/blob/v0.10.2/vllm/v1/core/kv_cache_manager.py#L260-L273)。W1 以 16 token 为页，W2 沿用 trace 的 256-token 块，同一引擎只预留一份共享块，至少留一个输入 token 算首字。外部路由仍在 Prefill 完成后看到更新。
- 每一步将各请求的新增长度和已有 KV 长度分别传给 [Frontier](frontier/README.md#多请求-prefill-计时)。含 Prefill 时走 eager，纯 Decode 走 FULL_DECODE_ONLY。一步内结束 Prefill 的请求共享首字时刻，末尾没算完的请求下一步优先继续。新到达的请求只在下一次启动时参加组批。
- 每个窗口的 `timing` 记录含 Prefill 的前向次数 `prefill_steps`、多条合批次数 `multi_prefill_steps`、最大条数 `max_prefill_batch`、按请求累计的分块数 `prefill_chunks`。仅因同批前序请求而新增的命中请求数、复用 token 数分别为 `same_step_hits` 和 `same_step_reused_tokens`。步数覆盖预热和排空，延迟按计分窗口内的到达请求统计。
- 沿用原模拟器的按完整请求预留 KV、GPU 与主机合并容量及软准入。GPU KV 预留量可能高于按分块分配的真实值。尚未模拟 vLLM 的抢占重算或跨层搬运，W2 也未加入后续 Decode 和反压。

### A100 运行方式

下列命令需要原始 trace、固定版本 Frontier 源码和拟合依赖，默认读取各自的 trace 目录。通过 `--trace`、`--start-ms` 指定实际数据和窗口起点。每次拟合使用新的工作目录，可用 `--frontier-source` 指定其他位置的同版本源码。多进程使用 Linux 单线程父进程共享拟合结果，其他环境可选择 `--workers 1`。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -B -m w1.run --mode e3 --legacy-pd --rate 0.8 --workers 8 \
  --multi-prefill --a100-fit-work artifacts/w1-multi-fit --output artifacts/w1-multi
python -B -m w2.kv --mode e3 --legacy-pd --services 6 --workers 8 \
  --samples 10 --sample-denominator 41 --candidates 128 \
  --multi-prefill --a100-fit-work artifacts/w2-multi-fit --output artifacts/w2-multi
```

两组默认单窗口回放 20 分钟，开头预热 2 分钟。加 `--windows 2` 可复现旧实验的两段独立回放。W2 抽样分区不随回放窗口数改变。W1 的 `--rate` 同比例缩放相对到达时间、窗口和预热时长，保留请求集合。如需在原时钟下按 KV 前缀保留 80% 请求，将 `--rate 0.8` 替换为 `--sample-fraction 0.8 --samples 10`，使用独立拟合和输出目录。详见[W1 抽样说明](../w1/README.md#按-kv-前缀分组抽样)。W2 的 `w2.kv` 会生成对照与分组两种样本，使用 `grouped` 目录对比历史分组实验。以上命令自动采用 A100 的 322,816 token 软准入上限，使用原生预测，不加载整步计时表。Python 接口通过 `dataclasses.replace(cfg, multi_prefill=True)` 和支持批预测的 `NativeTiming` 启用。

## 策略入口

| 决策 | W1 · Python | W2 · C++17 |
|---|---|---|
| 选择服务 | [routing.py](policies/service/routing.py) 的 `choose_service` | [selector.h](policies/service/selector.h) 的 `ServiceSelector::choose` |
| 选择引擎队列 | [selection.py](policies/engine/selection.py) 的 `choose_bucket` | [selector.h](policies/engine/selector.h) 的 `EngineSelector::bucket` |
| 共享队列、准入和工作窃取 | [admission.py](policies/engine/admission.py) 的 `drain` | [admission.h](policies/engine/admission.h) 的 `Admission::drain` |
| 按生成速度限制准入 | [tps.py](policies/engine/tps.py) 的 `TPSService` | 无 decode，TPS 回退到 Dynamic |

[服务策略表](policies/service/__init__.py)和[引擎策略表](policies/engine/__init__.py)将代码名映射到图表标签。[matrix.py](matrix.py) 依次生成两层策略的组合和配对种子。C++ 内核通过序号识别策略，增删策略时要同步核对 [types.h](prefill/types.h) 的枚举顺序以及[报告](../metrics/report.py)的排名范围。

- 服务层的 Weighted 按权重选址，Cache 和 Length 同时考虑负载与前缀复用。Pure 侧重缓存，Balanced 还统计近期未命中输入量。BinPack 优先填充可用服务。User 和 HRW 依赖标识，缺少对应字段时回退到 Weighted。
- 引擎层的 Fixed、Dynamic 从共享队列分配请求。Cache、Length、Isolated、Sticky、Multi 和 PD 先选引擎队列，准入时可能发生工作窃取。Batch 等待凑批或超时。Stage 只保留在 W1。
- W2 的长短服务分配和拓扑在 [w2/run.py](../w2/run.py) 中配置。仅在 Length 服务路由下启用一短八长。W2 的 Multi 复用 Cache 逻辑，PD 只做 prefill 选址。

## 策略修订和观测模式

W1、W2 共用[配置入口](modes.py)。`--mode legacy` 保留原实验，`--mode all` 在同一份输入上运行下表四组。比较旧版与 E0 可观察策略修订的综合影响。E1、E2 分别改变一项观测条件，E3 同时改变两项。运行单组时用小写名称，如 `--mode e3`。

| 模式 | 两层缓存信号 | 服务负载及 Balanced 统计 | 引擎负载 |
|---|---|---|---|
| E0 | 到达时实际可复用量 | 实时 | 实时 |
| E1 | 先前的路由目标 | 实时 | 实时 |
| E2 | 到达时实际可复用量 | 周期采样 | 事件更新 |
| E3 | 先前的路由目标 | 周期采样 | 事件更新 |

### 路由看到什么

[W1 观测层](observations.py)和 [W2 观测层](prefill/observations.h)只影响选址。执行时沿用原有 KV 池、并发限制、计时和淘汰规则。

- **前缀估计**。服务层共享一张索引，每个服务有独立的引擎索引。选定服务或初始桶后立即记录，在该桶排队或后来被其他引擎取走都不会更改这次记录。每个前缀可有多个目标，读写都会刷新整个键的有效期。默认 `--prefix-ttl-ms 900000`，超过单个窗口长度。窗口间冷启动。当前按零写入延迟处理，未模拟丢写。
- **探测位置**。服务层从 256 token 起探测二倍长度及相邻两档的中点，引擎层从 64 token 起探测二倍长度。W1 用 16-token 页表示前缀。W2 只有 256-token 块，因此跳过 64、128、384 三个位置。按目标最长命中长度除以输入长度，可达到 100%。物理复用仍须留下至少一个输入 token 计算首个输出。
- **负载可见时间**。服务采样周期由 `--report-ms` 设置，实验假设为 1,000 ms，0 表示连续可见。两层可另设 `--report-delay-ms`，默认 0。引擎随准入、完成等事件更新，队列长度始终实时可见。采样边界先处理完成事件和已有队列，再采样，最后处理同刻到达。没有丢报、网络抖动、异步竞争或故障恢复。
- **Balanced**。只计已完成 prefill 的实际未复用输入量，保留当前和之前五个 5 秒时间桶。上报模式只看到截止最近可见采样时刻的统计。没有外部 QPS 或缺失指标补值。

### 策略改动与近似

| 策略 | E0–E3 采用的规则 |
|---|---|
| BinPack | 队列为空且 prefill 利用率低于 0.6 才合格。取最小优先级值，同档按服务权重抽签。默认全同档，可用 `--service-order` 逐服务指定。 |
| 引擎 Cache | 第一轮压力为 prefill 数加排队数，第二轮按在途 prefill token 过滤。默认分数为 `20 × hit − running − queued`，以 2 为底抽签。保留实验自定义引擎命中权重 20 和服务命中权重 10。 |
| 引擎 Length | 以 `--length-window Z A B C D` 配置区间，按候选窗口归一化。默认参数为 0、24,576、24,576、ln(4)、49,152。`--extension-e`、`--extension-f` 默认各扩展 100%，取任务时在对应范围内比较队列总数与 `--length-steal-after`，默认 0。 |
| Batch | 每个服务首次等待至 4 条或 100 ms，后续有空闲引擎时立即领取至多 4 条。保留多引擎并行。 |
| Isolated、Sticky | `--batch-queue-size` 默认 10。Isolated 在当前类别积压达到队列容量的四分之一向下取整且低于容量时，以 30 秒冷却期调整长请求占比，必要时重分等待请求。每类至少一个引擎。Sticky 按容量的 90% 向下取整确定全局窃取阈值，相邻桶还要满足原窃取阈值。 |
| TPS | W1 将同一服务的引擎视为一个调度实例，按活动请求汇总速率，先考虑 200 ms 退避，再检查实例和本地容量。W2 缺少 decode，延续 Dynamic 回退。 |
| Dynamic | 默认仍为 FIFO。可用 `--dynamic-sorted` 打开按剩余 token 预算筛选、按长度排序抽取的近似路径，未建模按长短比例抽取。 |
| PD | 健康实例均参与服务。按运行数、Prefill 并发和 token 水位过滤，再按长短预算判断可行性、抽样择优和预测写回。修订模式可用 `--legacy-pd` 单独复现原来的 PD 选址。 |

### PD-Prefill 的长度预算

[Python 选址](policies/engine/pd_prefill.py)和 [C++ 选址](policies/engine/selector.h)对齐 `PrePdPrefillScheduler` 的常规服务分支。每个服务独立维护各引擎的预算，所有实例均为 SERVING。无备用实例、排空、扩缩容或故障切换。W1 和 W2 仍按各自的引擎执行模型回放。

1. 先排除已达运行数、Prefill 请求数或 Prefill token 上限的实例。全部超限时只保留三项之和最小的所有实例。选址后仍执行原有准入检查。
2. 对完整输入长度 `x`，满足 `x <= len1` 或 `x >= len2` 即可行。若有可行实例，从中无放回抽取约 10%，最少 3 台、最多 16 台，以候选数为上限。取 `ref - min(len1, ref) + min(len2, ref)` 最低者。参考长度默认取当前引擎 token 限制，至少为 1。同分时依次比较 Prefill 数、运行数、Prefill token 和实例编号。无可行实例时按离最近边界的距离、再按上述规则比较全部过载过滤后的候选。
3. 按 `PrefillBudgetEstimator.predictAfterInsert` 写回初始目标的预测预算。使用完整输入，不扣缓存。默认预测块为 4,096 token，SLO 系数 a、b 都为 2，独立于 Frontier 计算块。阈值、抽样及预测参数见 [PolicyConfig](policies/base.py)。抽样保留按请求配对的随机流，未复刻 Java 全局随机数序列。
4. 参照 `PdPrefillScheduler`，初始本地预算为 `(Integer.MAX_VALUE, 0)`。实际执行引擎的最后一个 Prefill 完成后，标记本地预算清空，在下一次 100 ms 刷新覆盖预测。每 15 秒续租重新发布本地预算。计时以回放开始为零，同刻定时器先于完成事件和到达。写回采用零通信延迟，等待队列保留事件驱动 FIFO 和统一准入规则。

现有 trace 不包含后端 `capacity_len1/2` 控制帧。两条回放路径均运行无帧逻辑，不合成 EDF 报告。Python 的 `Capacity.report` 还可接收完整或单字段上报，按 2 秒检查、15 秒过期恢复。当前实现只对齐上述选址与预算规则，不模拟 Redis 竞争、gRPC 拉取轮询或控制帧网络延迟。

W2 的修订模式从 Python 向原生内核传递服务权重、引擎命中与负载系数、长度窗口及 Top-K 参数。W1 的 Length 服务分工仍为两短一长，W2 为一短八长。Multi 仍复用单阶段 Cache，PD 只做选址，Stage 仅保留 W1 的简化批处理。排名继续排除这些简化项以及原实验中的回退项。

## 回放与计时

| 位置 | 作用 |
|---|---|
| [simulation.py](simulation.py) | W1 事件时钟、队列状态、请求入队和完成处理 |
| [frontier_cache.py](frontier_cache.py) 和 [page_pool.py](page_pool.py) | W1 混合组批和引擎本地 KV 页，支持 Python 与 C++ 页池 |
| [prefill/replay.py](prefill/replay.py) 和 [prefill/kernel.cpp](prefill/kernel.cpp) | W2 的 Python 调用接口、原生事件循环和前缀缓存 |
| [policies/base.py](policies/base.py) 和 [constants.py](constants.py) | 负载快照、策略权重、分块大小与每个引擎的 KV 预算 |
| [frontier/](frontier/README.md) 和 [efficiency.py](efficiency.py) | 由原生预测器或存档计时表返回整步与设备时长，估算设备忙时和 MFU |

模拟器不依赖具体日志格式。解析数据和启动实验请看 [W1](../w1/README.md) 与 [W2](../w2/README.md)。在仓库根目录执行 `python -m tools.demo --run` 可用合成输入检查两套回放。

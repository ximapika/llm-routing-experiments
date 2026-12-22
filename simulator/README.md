# 模拟器

每个请求先由服务路由选定一个 service，再由服务内的调度器决定进入哪个队列、何时分配给哪个 engine。W1 同时模拟 prefill 和 decode，W2 只模拟 prefill。两者共用策略名称、单引擎计时表和缓存容量设置。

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

W2 的修订模式从 Python 向原生内核传递服务权重、引擎命中与负载系数、长度窗口及 Top-K 参数。W1 的 Length 服务分工仍为两短一长，W2 为一短八长。Multi 仍复用单阶段 Cache，PD 只做选址，Stage 仅保留 W1 的简化批处理。排名继续排除这些简化项以及原实验中的回退项。

## 回放与计时

| 位置 | 作用 |
|---|---|
| [simulation.py](simulation.py) | W1 事件时钟、队列状态、请求入队和完成处理 |
| [frontier_cache.py](frontier_cache.py) 和 [page_pool.py](page_pool.py) | W1 混合组批和引擎本地 KV 页，支持 Python 与 C++ 页池 |
| [prefill/replay.py](prefill/replay.py) 和 [prefill/kernel.cpp](prefill/kernel.cpp) | W2 的 Python 调用接口、原生事件循环和前缀缓存 |
| [policies/base.py](policies/base.py) 和 [constants.py](constants.py) | 负载快照、策略权重、分块大小与每个引擎的 KV 预算 |
| [frontier/](frontier/README.md) 和 [efficiency.py](efficiency.py) | CPU 拟合及计时表插值，估算设备忙时和 MFU |

模拟器不依赖具体日志格式。解析数据和启动实验请看 [W1](../w1/README.md) 与 [W2](../w2/README.md)。在仓库根目录执行 `python -m tools.demo --run` 可用合成输入检查两套回放。

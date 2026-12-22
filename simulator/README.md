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

## 回放与计时

| 位置 | 作用 |
|---|---|
| [simulation.py](simulation.py) | W1 事件时钟、队列状态、请求入队和完成处理 |
| [frontier_cache.py](frontier_cache.py) 和 [page_pool.py](page_pool.py) | W1 混合组批和引擎本地 KV 页，支持 Python 与 C++ 页池 |
| [prefill/replay.py](prefill/replay.py) 和 [prefill/kernel.cpp](prefill/kernel.cpp) | W2 的 Python 调用接口、原生事件循环和前缀缓存 |
| [policies/base.py](policies/base.py) 和 [constants.py](constants.py) | 负载快照、策略权重、分块大小与每个引擎的 KV 预算 |
| [frontier/](frontier/README.md) 和 [efficiency.py](efficiency.py) | CPU 拟合及计时表插值，估算设备忙时和 MFU |

模拟器不依赖具体日志格式。解析数据和启动实验请看 [W1](../w1/README.md) 与 [W2](../w2/README.md)。在仓库根目录执行 `python -m tools.demo --run` 可用合成输入检查两套回放。

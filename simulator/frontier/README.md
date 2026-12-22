# 单引擎计时表

在仓库根目录使用 Python 3.10 或 3.11。首次运行先初始化子模块并安装依赖。生成过程只使用 CPU 和 Frontier 自带的公开算子测量，无需 GPU、请求日志或模型权重。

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

固定 Qwen3-235B-A22B、H200、TP8、PP1、EP1，采用均衡专家路由和 vLLM V1。每步最多 8,192 token。混合表最后一个 prefill 节点表示填满剩余预算。公开 attention 测量的上下文上限为 4,096 token，长上下文及带历史 KV 的 prefill 依赖模型外推。300 个混合批次的检查衡量插值相对 Frontier 原生预测的误差，无法衡量相对真机的误差。

上游 [NetX-lab/Frontier](https://github.com/NetX-lab/Frontier/tree/6bf5e3412b0af26a3df3b78947fc60a70b3db8b2) 采用 [MIT 许可](https://github.com/NetX-lab/Frontier/blob/6bf5e3412b0af26a3df3b78947fc60a70b3db8b2/LICENSE)，版权归 Frontier contributors 所有。本目录仅提供生成工具，计时表由本地生成。

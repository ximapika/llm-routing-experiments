# Qwen3-235B-A22B 的 A100 TP8 原生 Frontier 训练数据

这份训练包可在 CPU 上重新拟合 W1 到达速率 0.8 倍与 W2 按前缀组抽样 1/41 使用的同一预测器。无需业务输入、模型权重、GPU、vLLM 环境或外部实验目录。包内存放实测算子、通信和 CPU 数据，预测时直接调用 Frontier，不额外生成整步延时表。

## 使用

在仓库根目录运行。仅校验和解包需要 Python 3.10 及以上版本和标准库 lzma 支持。拟合还需要项目的 `third_party/Frontier` 子模块及 `simulator/frontier/requirements.txt` 中的 CPU 依赖，推荐 Python 3.11。固定 Frontier 版本为 `6bf5e3412b0af26a3df3b78947fc60a70b3db8b2`。使用不同目录的同版本源码时传入 `--source`。

```bash
profile=simulator/frontier/profiles/a100
python -B "$profile/refit.py" --verify
python -B "$profile/refit.py" --work ./artifacts/a100-fit-01
```

请为每次拟合选择新目录。拟合会自行解包并检查源码与训练输入，校验 94 层原生预测的四个探针，要求最大绝对误差低于 1e-8 ms。结果保存在 `artifacts/a100-fit-01/fit/native_fit.json`，训练数据在 `artifacts/a100-fit-01/inputs/`。仅需浏览数据时可用 `--unpack ./artifacts/a100-data`。解包约需 122 MB，文件系统不支持硬链接时空间用量会增加。

## 在模拟器中使用

新开一个 Python 进程，在导入模拟器前指定实测容量。以下示例在 CPU 上初始化一次，并以 1,234 个已缓存 token 的单路 Decode 为例预测整步耗时和设备耗时。每种策略、每个种子使用独立的时钟，可以复用同一个预测器。

```python
import os

os.environ["LLM_ROUTING_HBM_MIB"] = "81920"
os.environ["LLM_ROUTING_GPU_KV_TOKENS"] = "322816"

from simulator.frontier.profiles.a100.refit import make_timing

timing = make_timing("./artifacts/a100-fit-02")
wall_ms, device_ms = timing.new_clock().predict_step(0, 0, (1234,))
```

将 `timing` 作为原生计时源传给回放器，E3 的 `token_limit` 设为 322,816。固定源码不在默认子模块位置时，可传入 `make_timing(work, source=...)`。初始化要求新工作目录，避免不同训练输出混用。

实机使用 8 × A100-SXM4-80GB，每卡 81,920 MiB，vLLM 实际分配 20,176 页，每页 16 token，每个 TP8 引擎合计 322,816 个 GPU KV token。模型为 BF16、94 层、PP1、EP1，128 专家、top-8，使用 vLLM 0.10.2、FlashInfer、YaRN 5 倍、最长 163,840、每步最多 8,192 token、32 条请求。纯 Decode 使用 FULL_DECODE_ONLY，预填和混合步使用 eager。

## 内容与来源

| 解包目录 | 核验和使用方式 |
| --- | --- |
| `profiles/{cuda_event,record_function}` | 两种计时方式的 attention、linear_op 和 MoE，共六份原生输入。保留 Frontier 完整发布代次要求的伴随表 |
| `profiles/cpu`、`profiles/gap`、`cpu` | eager CPU、核间隙、Graph CPU 三份输入。Graph 表已经过原版 reducer 汇总，来自每批 12 步、32 档共 384 次回放 |
| `long_attn`、`long_decode`、`skew` | 原生 attention 补充训练集，各 1,443、1,575、930 行。保留实际 sweep、算子表、对应摘要和发布凭据 |
| `tp`、`graph_raw/custom_tp` | eager PyNCCL 和注册式 Graph 自定义 AllReduce 的逐 rank 观测及汇总。重新计算各轮最慢 rank 后交给 MeasuredCCBackend |
| `graph_raw/routing`、`engine.json` | 合成输入的逐层专家计数和引擎配置。按捕获宽度 1、2、4、8、16、24、32 各选代表直方图，另保留 15、17 用于核验 |

两次回放的拟合证据文件逐字节相同，保留为 `reference.json`，SHA256 为 `9b7c81429de27c1b40e7b97b3273150fe2a41a80cd183e5c572aa2769f1edbd2`。其中 fit_sources 和 graph_log_hash 记录原实验脚本和原始 Graph 日志摘要。精简适配器复用已发布的 CPU 统计与长序列实测计划，省去原始探针日志、重新采集步骤及历史回放结果。实际加载的 9 个训练 CSV、3 个长序列映射、2 个 TP JSON 和路由直方图均按原证据检查。

`training.tar.xz` 中只保留训练所需的文件。节点名、设备 UUID 已替换为一致的别名，发布元数据中的绝对路径已转为相对路径，原采集日志路径仅作来源记录。相应的 YAML、元数据摘要和发布指针已重算，实测 CSV 保持原字节。Graph CPU 采用同一采集的等值发布代次，其 CSV 摘要与两个目标回放相同。`index.json` 记录脱敏前的发布清单摘要及打包后的逐文件摘要。`SHA256SUMS` 覆盖训练包、适配器与核验输入。原生加载仍走 Frontier 严格 admission。

在服务器用此训练包独立重拟合，包含纯预填充、混合批次和两种纯 Decode 批量的 4 个探针，整步和设备预测相对归档的最大绝对差为 0 ms。该检查验证了拟合结果可复现。历史真机留出测试中，小批 Decode 存在系统性高估。共享长前缀的物理访存节省也未由此模型单独建模，绝对 TPOT 和硬件差距需结合真机验证。

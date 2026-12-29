# W1 DRAM 容量对照复核

在仓库根目录执行以下命令。复核只用仓库内的[逐次结果](runs.csv)和 [W1 基线](../w1-kv80/metrics.json)，无需 GPU、请求日志和服务器归档。

```bash
python -B -m unittest metrics.test_a100_dram
```

## 配对范围

- 按服务策略、引擎策略、抽样种子和调度种子匹配。10 份抽样使用种子 0–9，每份的调度种子为 7、17、…、97。
- [策略汇总](summary.csv)含 9 行，每行 100 对。[逐样本汇总](by_sample.csv)含 90 行，每行 10 对。512 GiB 覆盖基线报告列出的 7 个代表组合，768 GiB 只覆盖 Cache × Cache 和 Balanced × Cache。
- [样本 0、种子 7](sample0-seed7.csv)含 56 个可比组合，包含上述 7 个组合各一次。两档均为模拟。
- 逐次表有 1,698 条记录，其中 749 条来自 1 TiB 基线，749 条来自 512 GiB，200 条来自 768 GiB。7 次基线重跑仅用于验证，不重复计入。基线的 11 项共有指标和 GPU 超限标记可与原矩阵直接对照。原矩阵未发布淘汰页数和全窗新计算 token 数，这两项取自原回放归档。

## 计算方法

每次回放先计算分位数，再对配对集合等权求均值。带 `_1t` 的列为基线，`_diff` 为新档减基线，`_relative_pct` 为两个均值的相对变化百分比。复用率、达标率的差值以百分点计。`_lower` 和 `_same` 分别统计新档数值更低和相同的配对数。`gpu_over` 为单次超限标记，在汇总表中取均值，表示超限比例。

## 模拟配置

沿用 [W1 80% 抽样方法](../../../../w1/README.md#按-kv-前缀分组抽样)和[原生 A100 配置](../../../../simulator/README.md#a100-运行方式)。容量实验在服务器 CPU 上运行。每次回放在构造引擎前只替换 `Config.cache_tokens`，按每个 TP8 引擎的预算向下取整到完整页。可按以下方式从已生成的 A100 配置构造对照配置。

```python
from dataclasses import replace
from simulator.constants import KV_BYTES, PAGE

def with_dram(config, gib):
    assert config.token_limit == 322816
    pages = (gib * 2**30) // (PAGE * KV_BYTES)
    return replace(config, cache_tokens=322816 + pages * PAGE)
```

1,024、768、512 GiB 对应总容量分别为 3,178,512、2,464,576、1,750,656 token。原回放的抽样掩码、时钟、策略参数、GPU 准入容量和计时模型均保持不变。重新执行模拟需要原始输入和 Frontier 运行环境。

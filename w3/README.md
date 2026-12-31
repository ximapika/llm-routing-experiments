# W3 前缀分组抽样

选用的 5P + 3D 矩阵对 Qwen-Plus B 窗口按共享前缀抽取 36% 请求，保留原时间戳、顺序和完整前缀页，回放速率为 1×。原窗口长 600 秒，共 3,199 条请求，其中前 120 秒预热 503 条。每份样本共 1,152 条，预热 181 条、计分 971 条。

[模拟结果](../results/a100/w3/5p3d-kv36-dlength32/report.md) · [抽样摘要](../results/a100/w3/5p3d-kv36-dlength32/sampling.json)

## 核对选用的 36% 样本

从仓库根目录运行。输入为匿名 v1 格式的 `w3.json.gz`，不随仓库分发。`w3.sample` 命令行入口默认抽样 35%。复核选用结果时请显式调用 `sample(..., fraction=0.36)`，将每份样本与摘要中 `samples["36"]` 对应的记录比较。

```bash
python3 -B -m unittest w3.test_kv_sample
python3 -B - /path/to/w3.json.gz <<'PYTHON'
from hashlib import sha256
from pathlib import Path
import json
import sys

from w3.kv_sample import families, sample, stats
from w3.sample import load_anonymous

trace = Path(sys.argv[1])
assert sha256(trace.read_bytes()).hexdigest() == "5de7b30af22b373b4200d2084ba04bb0464953d84e28857b3765f852f2264433"
audit = json.loads(Path("results/a100/w3/5p3d-kv36-dlength32/sampling.json").read_text())
rows = load_anonymous(trace)
groups = families(rows)
assert len(groups) == audit["groups"] and stats(rows) == audit["source"]
expected = audit["samples"]["36"]
assert len(expected) == 10
for seed, entry in enumerate(expected):
    chosen, info = sample(rows, groups, seed, fraction=0.36)
    assert dict(info, **stats(chosen), sample=seed, split_groups=0) == entry
print("已核对全部 10 份样本")
PYTHON
```

每份记录的 `sample_sha256` 是将入选下标按升序用英文逗号连接后计算的 SHA-256，下标从 0 开始，字符串末尾无换行。核对过程只读取匿名包，不写出任何逐条请求或页编号。

## 采样规则

1. 从头到尾对整个窗口分组，允许同一组跨越预热边界。每页 16 个 token，页编号编码从根开始的完整路径。先按第 256 个 token 对应的页编号分组。仅将超过 64 条的组按 512、1,024、2,048、3,072、4,096、8,192、12,288、16,384 个 token 依次细分。
2. 输入短于 256 个 token 的请求逐条处理。在更深层次，不足下一深度的同父组请求若不超过 64 条则保留为一组。此子组超过上限，或细分至最终深度后仍超过上限时，退回逐条处理。`split_groups` 统计最终分组被部分选中的数量。它为 0 时仍可能有跨组的共享前缀被丢弃。
3. 总条数和预热条数分别乘以 0.36 并使用 Python 的 `round` 取整，两者之差为计分条数。每个抽样种子生成 128 种确定性组顺序，按剩余配额整组纳入。无法同时满足两项配额的候选被舍弃，全部失败则报错。
4. 依据每分钟请求量，以及计分和预热的输入、decode token 量偏差选出候选。每条请求的 decode 量为输出长度减一，预热 token 量的权重为计分的四分之一。筛选过程只使用流量特征。路由种子为 7、17、…、97，与抽样种子分开。
5. `potential_pct` 衡量计分输入中理论可复用 token 的比例。每份样本从空缓存开始，按原序先查询再登记完整页，未入选请求不会贡献前缀，命中后至少保留最后一个输入 token 用于计算。此指标假设所有请求共享无限容量、零写入延迟的缓存。真实回放的 KV 命中率还受路由、并发和容量影响。

## 输入格式

匿名包是 gzip 压缩的 JSON 对象，包含 `version=1`、`seeds`、`cohort` 和 `records`。`cohort` 提供模型、窗口、起止毫秒时间、请求数及计分请求和 token 总量。每条记录的六个字段依次为相对到达毫秒、输入长度、输出长度、Sticky 桶或空值、连续页段、配对随机数。相对到达时间须在 `[0, 600000)` 内且非递减，时间相同的记录保留原序。每个页段形如 `[起始页编号, 连续页数]`，展开后的完整页数须为 `input_tokens // 16`。每条记录应附带 40 个路由随机数。

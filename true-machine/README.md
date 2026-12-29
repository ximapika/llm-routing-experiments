# H20 真机双层调度验证

[实测和模拟对照](RESULTS.md) · [调度适配](live_policy.py) · [vLLM 上报](vllm_steps.py) · [独立回放](simulate.py)

在 4 台各有 8 张 H20 的服务器上，每台运行一个真实的 vLLM TP8 引擎。节点 0 另起一个 CPU 进程，依次执行 service 选择、各 service 内的 engine 选择和准入。两个 service 有各自的候选引擎、排队和策略状态，共用一个调度进程和单调时钟。实验测量从请求到达调度器到它收到生成事件的时间，包括跨机通信。不含分词、OpenAI HTTP 网关和文本传输。

| service | engine 0 | engine 1 |
|---|---|---|
| 0 | 节点 0 | 节点 1 |
| 1 | 节点 2 | 节点 3 |

## 调度和上报

- [cases.py](cases.py) 采用最近 H20 共置回放的 W1 E3 配置。缩小为两个等权 service，每个两个引擎，种子 7。每引擎 32 个请求槽，512,000 token 准入水位，Prefill 上限 4 个、65,536 token，沿用原来的准入前检查和队列窃取规则。历史矩阵的 PD 选项为 `pd_budget=False`。
- [live_policy.py](live_policy.py) 直接调用仓库的 [service 策略](../simulator/policies/service/)、[engine 策略](../simulator/policies/engine/) 和 [观测逻辑](../simulator/observations.py)。抽签由种子、请求 ID 和阶段决定。缓存估计在选择时发布，service 从 256 token 开始探测，engine 从 64 开始，TTL 为 900 秒。实际命中只取 vLLM 返回的缓存 token 数。路由端的镜像页池用于诊断，不决定 E3 的命中估计。
- [worker.py](worker.py) 在每次接单和每个同步 V1 计算步后，读取调度器的实际请求集合。上报已接单的请求数、总 token、未出首 token 的请求数及其输入 token、内部等待数和物理 KV 占用。每步附带序号、各请求的调度宽度、已有 KV、阶段、输出增量、首次命中、完成和抢占信息。分块未结束也上报。发送后继续推进，不逐 token 等待控制端确认。
- [coordinator.py](coordinator.py) 在派发时先占位，收到确认后移除在途标记。每个上报均检查「引擎实测值 + 尚未确认的占位 = 准入账本」。首次输出从 Prefill 转到 Decode，最后一次输出释放槽位。engine 层使用即时变化和真实待派队列，service 层在最近的 1 秒采样边界读取上报，额外延迟为 0。两层没有共用一份过时快照。丢步、重报、计数不符、抢占或未清空会使试验失败。
- [vllm_steps.py](vllm_steps.py) 按 H20 的测量清单启动 vLLM 0.10.2 V1、FlashInfer 0.3.1、PyTorch 2.8.0、Qwen3-235B-A22B BF16，TP8、PP1、EP1。YaRN ×5，最大上下文 163,840，启用 APC、16 token 页和 8,192 token 分块。纯 Decode 用 FULL_DECODE_ONLY，捕获 1、2、4、8、16、24、32。含 Prefill 的步用 eager。实际组批交给 vLLM。
- 模拟侧的逻辑 KV 为每引擎 3,485,520 token，其中 GPU 629,824，另有等效 1 TiB 的主存扩展。真机使用 90% 显存预算、无 host KV 卸载，启动后逐台核实容量。每组测试即使全部调到一台引擎也小于 GPU KV 容量。这次不验证换页和主存扩展。

## 测试输入和结果口径

内置三组各 24 条合成请求。独立生成固定的 token ID，家族内构造复用，页 ID 由完全相同的 token 序列逐页累计计算。没有读取私有日志。通过 `ignore_eos=True` 固定生成长度，保留真实权重计算和采样。每台启动后先验证冷请求、8192+16 分块、重复与部分命中、混合批次及纯 Decode，再清 KV。每组开始前再次清 KV。

| 测试 | 目的 |
|---|---|
| calibrate-Cache-Cache | 8 个不同长度的前缀，三轮依次为冷请求、相同输入、保留一半后续写，检查复用与低并发计时 |
| burst-Cache-Cache | 前 18 条间隔 5 ms，另 6 条在 1 秒采样边界后到达，覆盖排队、动态组批、单 token 完成和上报 |
| burst-Weighted-Fixed | 复用同一组到达计划、输入、输出长度和种子，换用独立的 service 策略和共享队列准入 |

[compare.py](compare.py) 先从原始上报独立复算每一步的活跃请求、上下文增长、准入量、命中和输出总量。对默认两组策略，[audit.py](audit.py) 固定实测事件时间，从零重建采样、前缀估计、评分抽签、排队和准入，并逐次核对服务与引擎。然后按调度器实际记录的到达时刻做独立 Frontier 回放，两层策略重新选择目的地，不锁定真机路径。最后按实测批次逐步对比单步计时，包括多条 Prefill。每条请求单独传入新增长度和已有 KV 长度。诊断用的步开始时间由收包时间减去该步实测时长估算。单步对照时，如果一个引擎在本组的第一步是纯 Prefill，就按空闲启动处理。后续按 500 ms 间隔判定。

TTFT 是到达到首 token 的时间。TPOT 是从首 token 到结束的时间除以输出数减一，排除单 token 请求。分位数按最近秩，KV 复用率是已复用输入 token 总数除以总输入数。相对偏差为模拟值除以实测值减一。每组都运行到排空。单次小样本只作功能和量级校验。

## 运行

在仓库根目录执行。Python 3.10 或以上可运行 CPU 单测。权重和 vLLM 只在服务器上使用。

```bash
PYTHONPATH=. python3 -B -m unittest discover -s true-machine -v
```

四台机器需要能访问同一个共享工作目录、模型和环境。核对 SSH 主机指纹及 GPU 空闲状态后，把下例的目录、SSH 别名和模型位置替换为本地配置。首次准备使用新目录，只传输已提交的源码与报告。控制端绑定私网 IP，以带认证但未加密的 TCP 传输 JSON，只适合可信内网的合成测试。

```bash
set -euo pipefail
export TRUE_MACHINE_ROOT=/shared/h20-replay
hosts=(gpu-a gpu-b gpu-c gpu-d)
export H20_SSH_HOSTS="${hosts[*]}"
ssh "${hosts[0]}" "umask 077; mkdir '$TRUE_MACHINE_ROOT' && mkdir '$TRUE_MACHINE_ROOT/src'"
git archive HEAD simulator true-machine |
  ssh "${hosts[0]}" "umask 077; tar xf - -C '$TRUE_MACHINE_ROOT/src'"
ssh "${hosts[0]}" "ln -s '/shared/models/Qwen3-235B-A22B' '$TRUE_MACHINE_ROOT/model' &&
  bash '$TRUE_MACHINE_ROOT/src/true-machine/prepare.sh'"
```

[prepare.sh](prepare.sh) 使用 `python3.11`（可用 `PYTHON` 指定）创建环境，安装并核对 [GPU 依赖锁](gpu-requirements.lock)。也可在准备节点上用 `H20_VENV` 指定已验证的 venv 来复制依赖。模型通过工作目录下的 `model` 链接读取，不复制权重。可用 `warm_weights.py --model <模型目录>` 在各节点顺序预读权重；已有 FlashInfer 编译缓存可放入工作目录的 `flashinfer-cache/`。

```bash
bash true-machine/cluster.sh check01
```

[cluster.sh](cluster.sh) 按 `H20_SSH_HOSTS` 指定的顺序启动四个 TP8 worker，首节点也运行控制器。若首个 SSH 别名的 `HostName` 不是私网 IPv4，请显式设置 `CONTROLLER_IP`。每个任务使用新名称；`REPEATS=3` 在同一批引擎中测三轮。日志留在共享工作目录的 `jobs/` 下，下载的原始 JSON 和设备清单保存在本地忽略的 `true-machine/runs/`。可用 `coordinator.py --cases` 选择其他组合，写法为 `负载-Service标签-Engine标签`，负载可选 calibrate 或 burst。

## 重新做模拟对照

设置 `PROFILES` 为 H20 归档中的 `h20-pressure-20261228` 目录，保留归档相邻的 `h20-20261228/raw/profiles`。将 `FRONTIER` 指到 Frontier 源码 `6bf5e3412b0af26a3df3b78947fc60a70b3db8b2`，将 `FIT_PY` 指到本地拟合环境的 Python。以下步骤只用 CPU，从仓库根目录执行。

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
"$FIT_PY" -B true-machine/compare.py true-machine/runs/check01 \
  --profiles "$PROFILES" --source "$FRONTIER"
"$FIT_PY" -B true-machine/plot.py true-machine/runs/check01
```

默认独立回放采用串行 Prefill，结果写入 `paired/`。为 `compare.py` 和 `plot.py` 同时追加 `--multi-prefill` 即可使用多请求组批，输出目录为 `paired-multi/`。独立回放的 `steps[].prefills` 记录每条输入的 ID、当前新增长度、已有长度和是否为最后一块。图以真机延迟为横轴，模拟延迟为纵轴，导出 PNG、PDF 及 SVG。其中 `summary.json` 是对照摘要，`*-jobs.csv` 是逐请求落点和延迟，`*-steps.csv` 是按实际批次的计时检查，`native_fit.json` 与 `consistency.json` 保留拟合和数值核验。默认使用上一轮 H20 的等价加速求值，启动时与 94 层原生预测交叉验证。加 `--strict` 可逐形状调用全层原生接口。

若启动时使用 `REPEATS=3`，给 `compare.py` 追加 `--repeats 3`。再分别用 `plot.py --index 1`、`--index 2`、`--index 3` 画各轮图，或用 `--index 0` 叠加所有轮次。相同请求在不同重复中会有多个点。

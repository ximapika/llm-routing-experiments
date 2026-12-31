# A100 真机双层调度验证

## W2 · 6 个服务，每个服务 2 个预填引擎

[模拟范围](../results/a100/single-window/w2-15min-512/report.md) · [样本 7，种子 17](../results/a100/single-window/w2-15min-512/sample7-seed17.csv) · [控制器](w2_controller.py) · [策略适配](w2_policy.py) · [指标](w2_report.py)

W2 仅测 PD 分离部署中的 P 池。每个 TP8 引擎使用 512 GiB 主机 KV，vLLM 生成首个 token 即结束。控制器统计实际 decode 步数，预期为零。计时覆盖实际组批、缓存恢复和首 token 采样，未运行 D 池、跨池 KV 传输或反压。模拟计至预填完成，未单独建模主机传输与抢占重算。

采用既有 1/41 长前缀分组样本的前 15 分钟。2,574 条请求中前 120 秒预热 359 条，按计划到达选择后 780 秒的 2,215 条计分并跟踪到排空。短（≤2,048）、中、长（≥32,768 token）分别为 619、677、919 条。分档阈值与 Length 策略的选址阈值不同。W2 的 Length 仅服务 0 偏好短请求，另 5 个偏好长请求。路由前缀探测以完整的 256 token 块为依据，vLLM 的 GPU 缓存命中按 16 token 页记录。

本轮选取已归档的样本 7、种子 17，与同一轮的模拟逐项配对。每组只计一次完整实测，不能从本轮推断跨样本、跨种子的波动。首批依次覆盖 Length × Dynamic、Cache × Dynamic、Weighted × Dynamic、Length × Fixed、Cache × Batch 和 BinPack × Isolated，便于比较同一请求层策略以及不同长度的延迟极值。

### 运行与检查

使用独立工作目录，避免与 W1 共用结果和启动标记。将源码放在 `src15/`，保留上面的配对 CSV 和代码的相对路径。使用相同的 GPU 运行环境、LMCache 插件和依赖，匿名输入放在 `data/w2.json` 和 `data/w2.npz`。[加载器](w2_input.py)核对上游包摘要、抽签顺序和真实请求长度，按完整前缀路径生成输入，每组使用独立缓存命名空间。原始输入和服务器信息保留在私有环境中。

在该工作目录下用全新的任务目录启动一次控制器和 12 个 worker。下列命令中的 `RUN` 是任务目录名，`MASTER` 是控制器内网地址，`INDEX` 是各节点唯一编号 0–11。相邻两台构成一个服务。控制器和各 worker 分别运行在对应节点上。

```bash
mkdir -m 700 -p "jobs/$RUN" results15
bash src15/real-machine/w2_node.sh "$RUN" control --host "$MASTER"
bash src15/real-machine/w2_node.sh "$RUN" "$INDEX"
```

控制器在所有节点完成启动探针后才发流。每组开始前核对 12 个引擎重置回执，检测在途请求、GPU 缓存残留及首请求命中。DRAM 旧块按 LRU 淘汰，未逐组物理擦除。若发生整组实例重建，保留中断记录，已完成策略跳过。以下命令支持附加 `--watch-job "jobs/$RUN"` 持续更新。

```bash
python3 -B src15/real-machine/w2_cache_audit.py data results15
python3 -B src15/real-machine/w2_report.py results15
```

## W1 · 3 个服务，每个服务 4 个共置引擎

[W1 真机结果](../results/a100/single-window/w1-real-machine/README.md) · [实测与模拟逐组对照](../results/a100/single-window/w1-real-machine/report.md) · [缓存审计](../results/a100/single-window/w1-real-machine/cache_audit.csv)

正式 W1 入口为 [w1_controller.py](w1_controller.py) 和 [w1_node.sh](w1_node.sh)。一次启动 12 个持久 TP8 引擎，按 [配对模拟表](../results/a100/single-window/w1-real-machine/seed7_all56.csv) 选择样本 5、调度种子 7 的 56 组可比策略。顺序见 `w1_controller.order()`。每组只计一次完整实测。控制器使用 E3 的 3 × 4 拓扑、32 槽和 322,816 token 准入阈值，物理容量由 vLLM 启动后报告。每台独立使用 8 × 64 GiB 主机 KV，控制器的 GPU 加主机缓存预算为 1,750,656 tokens，GPU 页长 16，LMCache 只保留完整的 256-token 块。GPU 和主机缓存可能有重叠。

### 运行准备

使用私网和共享目录。将本仓库放在工作目录的 `src15/`，模型和 A100 环境的路径在 [w1_node.sh](w1_node.sh) 中设置。使用原 A100 的 Python 3.11、vLLM 0.10.2、torch 2.8.0+cu128、FlashInfer 0.3.1。保留原环境，另将 LMCache 0.3.7 安装到工作目录的 `connector/`，缺少的运行依赖放到 `deps/`。本次额外依赖为 aiofile 3.14.0、aiofiles 25.1.0、caio 1.0.1、awscrt 0.38.3、cufile-python 0.2.0、nvtx 0.2.17、redis 8.2.1、sortedcontainers 2.4.0 和 setuptools_scm 8.3.1。启动前确保单机有足够可锁定内存。该集成限定上述版本，使用 [W1LocalConnector](w1_connector.py) 统一 Python 3.11 下缺省元数据的哈希输入。启动探针要求清理 GPU 后确实可从主机恢复 8,192 tokens。

[w1_input.py](w1_input.py) 读取连续单窗口匿名包 `w1.json`、`w1.npz` 和 `keep.npy`。三者来自服务器 A100 目录的 `single-window-20261229/kv1/`。对原始 20 分钟的 6,057 条请求统一建前缀索引，按 80% 共享前缀分组抽样掩码 `keep[5]` 取样。之后截取原始区间 [300, 1200) 秒，减去 300 秒作为本次时间原点。保留 3,585 条请求的原始间隔、页路径和三阶段抽签。每台计时前将完整页展开为确定的 16 个 token，尾页独立生成。未选请求不发送，不预先写 KV。输入保留原始长度与共享关系，未还原业务文本。

工作目录的 `outputs/a100-w1-kv80-15min-20261229-samples/` 应包含模拟归档的 `seed7_all56.csv` 和 `result.json.gz`。在工作目录中创建一个新任务目录 `jobs/任务名`，权限 0700。在首节点运行 `bash src15/true-machine/w1_node.sh 任务名 control --host 私网IP`，另在每台节点运行 `bash src15/true-machine/w1_node.sh 任务名 序号`，序号为 0 到 11，连续四台构成一个服务。长任务通过作业系统或 nohup 托管。控制器等待所有探针通过并核对设备后自动执行。可在任务目录放置 `pause` 使下一窗等待，移除后继续。放置 `finish` 可在窗口边界正常结束。控制器不因延迟偏差、等待或抢占退出。

### 整组实例重建后的恢复

本地源码在 `real-machine/`，NAS 上已冻结的运行快照仍使用 `src15/true-machine`。在跳板机的私有运行环境中设置 `W1_DLC_JOB_ID`（任务 ID）和 `W1_VPC_CIDR`（IPv4 网段），再执行 `python3 -B w1_nodes.py --sdk`，使用当前已授权的 DSW 身份查询运行中的 12 个节点。也可用 `--stdin` 核对本地 GetJob 响应。地址表、实际配置和原始响应均不纳入 Git。

[w1_recover.py](w1_recover.py) 在跳板机专用目录内运行，依赖同目录的 [w1_nodes.py](w1_nodes.py) 和 [w1_rebuild.sh](w1_rebuild.sh)。还需设置 `W1_NAS_ROOT`（NAS 工作目录绝对路径）和 `W1_PLAN_SHA256`（已核验的 `jobs/w15a/plan.json` 的 SHA-256）。先用 `--adopt w15b --hosts` 加主节点及 worker 编号顺序的 12 个 IP 记录正在运行的实例，然后无参数启动监控。只在首次接管时执行 adopt。每 180 秒查一次 GetJob，全部实例 UID 更新且启动时间更晚时，核对 12 台的身份、GPU、进程与 NAS 基准计划，再复查一次 GetJob。通过后使用新的作业目录，在 NAS 持有控制器文件锁。只有已开始且缺少完成文件的策略会移至 `jobs/旧作业名/interrupted/策略名/`，保留中断记录后从冷启动补跑。完整组不再运行。

监控状态见跳板机专用目录内的 `state.json`、`last.json` 和 `supervisor.log`。放置 `STOP` 只会停止自动恢复。查询失败或仅部分实例更换时不启动第二个控制器。恢复机制针对本轮固定配置和同一任务 ID，跳板机自身重建后需重新确认当前运行状态。

### 产物与计分

工作目录的 `results15/策略名/w0.json` 保存单窗逐请求结果和 12 份重置回执，另存决策和逐步 JSONL，`progress.json` 约每 10 秒更新。每个策略以独占创建的 `.started` 文件防止重复发送。再次启动会跳过已经开始的窗口。中断的策略需标注为未完成。

单窗原速回放 900 秒。前 120 秒预热，后 780 秒按计划到达时间选取 3,137 条请求跟踪至排空。分位数用最近秩，TPOT 排除单 token 输出，共 3,132 条。吞吐按计分期间完成量计算。真实 vLLM 自主组批，模拟开启多条 Prefill。该样本按模拟表现筛选，仅对照同样本、同种子的结果。

```bash
python3 -B src15/true-machine/w1_report.py results15 --watch-job jobs/任务名
```

报告生成 `results15/report.md` 和 `results15/summary.csv`。报告和缓存核查均可附加 `--watch-job jobs/任务名`，每个窗口完成后自动更新。在 cgroup v1 节点可另用 `python3 -B src15/true-machine/w1_health.py jobs/任务名 序号` 每 30 秒记录该容器的内存使用、OOM 计数和进程数。

### 冷启动核查

每个窗口在所有已准入请求完成、服务队列排空后结束。下一窗使用新的 Router，12 个引擎分别执行 `reset_prefix_cache()`，清空 GPU 前缀索引。LMCache 的 DRAM 池常驻，旧窗口的条目仍可能存在，依靠首 token 隔离和 LRU 淘汰。相同窗口内的 120 秒预热与正式计分共享缓存。

从运行目录执行 `python3 -B src15/true-machine/w1_cache_audit.py "$W1_DATA" results15` 生成 `results15/cache_audit.csv`。核查每个策略的掩码、请求集合和 12 份重置回执。每次缓存命中都应能在同一窗口、同一引擎、已准入的其他请求中找到匹配前缀。同时准入的请求不能互相作为唯一来源。该检查可发现缺少来源的复用，无法证明每个可行的来源就是实际来源，也不检查 DRAM 物理擦除。

## 历史 H20 小样本实验

以下为旧版 H20 的测量记录与复现说明。复现该旧环境请使用历史提交 fc73c46。当前 worker 已切换到上述 A100 + LMCache 部署。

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

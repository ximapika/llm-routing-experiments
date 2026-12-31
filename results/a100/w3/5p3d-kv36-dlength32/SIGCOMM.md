# W3 论文版延迟矩阵

[矢量 PDF](latency-sigcomm.pdf) · [600 dpi PNG](latency-sigcomm.png) · [英文图注及 LaTeX 插图代码](latency-sigcomm.tex) · [72 组数值](latency-sigcomm.csv) · [绘图脚本](plot_sigcomm.py)

![8 种 Prefill 和 9 种 Decode 策略下的 TTFT P90 与 TPOT P99](latency-sigcomm.png)

## 结果与范围

固定 Cache 做 Prefill，DenseBalanced 将 TPOT P99 从 Dynamic 的 56.71 降到 45.30 ms/token，降幅为 20.12%。两组的 TTFT P90 都为 1.793 秒，100 次回放都符合 GPU KV 容量限制。固定 PD 做 Prefill，TPOT P99 从 56.57 降到 45.73 ms/token，降幅为 19.17%。

整个矩阵中有 29/72 个组合全程符合容量限制。在这些组合中，Dynamic 或 Fixed 做 Prefill、DenseBalanced 做 Decode 的 TPOT P99 最低，为 44.87 ms/token，TTFT P90 为 3.652 秒。新列中 Isolated 做 Prefill 的组合有 1/100 次超过限制，峰值为 323,536 token，TPOT P99 比同一行的 Dynamic 高 2.85%。

- 数值是每次回放先计算分位数，再对 10 份样本 × 10 个调度种子等权平均。最后一列 DenseBalanced 指本文评估的新增策略。所有策略使用 Qwen-Plus B 同一窗口的 36% 前缀保护抽样，保持到达时间不变。模拟 A100 80 GB，5P + 3D，每引擎 TP8。Prefill Length 为 24K、双向扩展 100%，Decode Length 为扫描选取的 32K、双向扩展 0%。
- 边框和粗体标出各面板中未超限组合的最低均值，未舍入值相同的组合并列。† 表示至少一次回放中单引擎活跃及预留 KV 超过 322,816 token。统计仍包含超限回放。蓝色色阶分别在 9 秒和 120 ms/token 处饱和，单元格里的数值不截断。
- 这是一次模拟器内的探索比较。DenseBalanced 的系数和 Length 配置均在同一窗口上探索过。该图不含额外重抽样或独立窗口结果，不能据此推断其他工作负载或真机集群的收益。

## 新增的 Decode 策略

DenseBalanced 对共享队列的队首请求逐个选址。先检查并发和逻辑水位，再按 16 token 页估计加入请求后的 GPU KV 需求，完整前缀页可共享。计入传输中的请求和已经排队等待传输的请求，预留待处理 token，不使用未来输出长度。若没有可用引擎，保留队首等待。对候选引擎取下式最小值，平局沿用配对随机数。

    Cᵢ = 0.01540096 × (L − Hᵢ) + 140 × Qᵢ + 18 × Nᵢ + 7 × Kᵢ / 10,000

L 为输入 token 数。Hᵢ 为该引擎历史分配记录中每隔 256 token 探测得到的最长匹配前缀长度。首项按每 token 385,024 字节、200 Gbit/s 折算传输毫秒。Qᵢ 为包含正在传输请求的 DMA 队列长度，Nᵢ 为未完成请求数，Kᵢ 为这些请求的逻辑 token 总数。三个惩罚系数固定为 140、18、7。历史索引可能含未完成传输或已经淘汰的页，实际拷贝耗时使用物理缓存命中数。调度使用模拟器即时状态，尚未计入真实上报时延。新增策略同时改变了准入检查和选址打分，不能将全部收益归因于其中一个因素。

## 复核与排版

在本目录运行 `python3 -B plot_sigcomm.py`。脚本读取 [6,400 条原回放](runs.csv.gz) 和 [800 条新增回放](densebalanced-runs.csv.gz)，核对每格的抽样和种子组合、关键指标和原汇总，生成 8 × 9 的 CSV、PDF 和 PNG。原版 8 × 8 图片、汇总、排名和散点图保持独立。补跑的 800 条 Dynamic 对照在已发布的 157 个字段上完全复现原矩阵，已有的 200 条 Cache 和 PD 行 DenseBalanced 结果也逐条一致，未重复计数。

按 [SIGCOMM 2027 投稿说明](https://conferences.sigcomm.org/sigcomm/2027/submission/) 的双栏版心制作跨栏图，宽 6.99 英寸，使用嵌入式 Times New Roman 字体。图注放在图外，图中文字最小为 10 pt。将 PDF 和同名 .tex 文件放到论文主文件旁，在正文中使用 `\input{latency-sigcomm}`，通过 `\ref{fig:w3-latency}` 引用。图注与替代文字已在 acmart 的 sigplan 双栏审稿版式下试编译。

**同时考虑 TTFT 和 TPOT，建议选 Cache × Dynamic。** 它与 Cache × Fixed 逐次一致，均在帕累托前沿。相对 PD × Length，TTFT P90 缩短约 1.58 秒，TPOT P99 增加 0.14 ms/token。PD × Length 的 P99 仅比 PD × Dynamic 低 0.002 ms/token，100 次配对仅有 44 次更低，按样本均值则为 5/10。这个名次差距不足以说明两者在真机上有稳定差异。

**固定 Prefill 为 Cache，Decode 有明显的尾延迟差异。** Cache 比 Dynamic 的 D 复用率高 11.74 个百分点，平均传输耗时少 37.40 ms，但平均 D 准入等待为 53.62 ms，Dynamic 为 0.21 ms。Dynamic 将 TPOT P99 降低 24.75%，这两组都未触及 GPU KV 水位，也都没有达到 D 总等待队列的背压阈值。P95 仍是 Cache 较低。固定 D 为 Dynamic 时，PD 的首字仍慢于 Cache，P 侧复用率分别为 66.65% 和 83.31%。

**容量与排队分别检查。** 全部 48 个超限组合都在 D 侧超过水位。未筛选的最低 P99 是 Dynamic × Length 与 Fixed × Length（56.073 ms/token），各有 1 次超限。Cache × Length 有 1 次超过水位 32 个 token，其 P99 相对 Cache × Dynamic 仅低 0.053 ms/token。未超限的 16 个组合包含 D 为 Batch 的 8 组，这一列的 TPOT P99 均超过 6,700 ms/token，存在严重积压。

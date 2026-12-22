"""Frozen H200 TP8 simulator geometry. One pool per engine."""

PAGE = 16
PREFILL_BLOCK = 256
TP = 8
CHUNK = 8192
KV_BYTES = 94 * 1 * 128 * 2 * 2 * TP  # One replicated KV head per rank.
WEIGHT_BYTES_PER_RANK = 58_646_855_680
HBM_PAGES = (141 * 2**30 * 9 // 10 - WEIGHT_BYTES_PER_RANK) // (PAGE * KV_BYTES // TP)
DRAM_PAGES = 2**40 // (PAGE * KV_BYTES)
CACHE_TOKENS = PAGE * (HBM_PAGES + DRAM_PAGES)

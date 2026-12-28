"""TP8 engine geometry. Override HBM before importing the replay modules."""
import os

PAGE = 16
PREFILL_BLOCK = 256
TP = 8
CHUNK = 8192
KV_BYTES = 94 * 1 * 128 * 2 * 2 * TP  # One replicated KV head per rank.
WEIGHT_BYTES_PER_RANK = 58_646_855_680
HBM_MIB = int(os.environ.get("LLM_ROUTING_HBM_MIB", 141 * 1024))
HBM_PAGES = (HBM_MIB * 2**20 * 9 // 10 - WEIGHT_BYTES_PER_RANK) // (PAGE * KV_BYTES // TP)
if HBM_PAGES <= 0:
    raise ValueError("HBM budget cannot hold TP8 weights and one KV page")
if "LLM_ROUTING_GPU_KV_TOKENS" in os.environ:
    # The initialized vLLM worker accounts for additional runtime allocations.
    measured = int(os.environ["LLM_ROUTING_GPU_KV_TOKENS"])
    if measured <= 0 or measured % PAGE or measured > HBM_PAGES * PAGE:
        raise ValueError("invalid measured GPU KV capacity")
    HBM_PAGES = measured // PAGE
DRAM_PAGES = 2**40 // (PAGE * KV_BYTES)
CACHE_TOKENS = PAGE * (HBM_PAGES + DRAM_PAGES)

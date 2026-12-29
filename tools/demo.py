"""Generate tiny, artificial workloads and timing tables for a CPU smoke test."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from random import Random
import subprocess
import sys

from simulator.constants import CHUNK, PAGE
from simulator.frontier.time import DEVICE, GRID, MIXED

WINDOW_MS = 30_000


def write_timing(directory: Path):
    """Exercise the lookup and interpolation paths without distributing data.

    These deliberately simple costs are NOT a fit or a hardware benchmark.
    Use simulator.frontier.export for any performance comparisons.
    """
    directory.mkdir(parents=True, exist_ok=True)
    meta = dict(frontier_commit="demo", model="Qwen3-235B-A22B", gpu="H200",
                tp=8, pp=1, ep=1, chunk=CHUNK, idle_threshold_ms=500)
    prompts = [1, 256, 2048, CHUNK]
    history = [0, 8192, 65_536, 163_840]
    total = [0, 32 * history[-1]]
    batches = list(range(1, 33))

    def prefill(q, c):
        return 12 + 0.16 * q + 0.0000004 * q * c

    def decode(b):
        return 45 + 0.45 * b

    def tables(scale):
        def grid(idle):
            return [[scale * (prefill(q, c) + idle) for c in history] for q in prompts]
        return dict(meta, prefill=dict(q=prompts, c=history, ms=grid(0), idle_ms=grid(4)),
                    decode=dict(batch=batches, total_kv=total,
                                ms=[[scale * decode(b)] * len(total) for b in batches]))

    def write(name, obj):
        (directory / name).write_text(json.dumps(obj, allow_nan=False) + "\n", encoding="utf-8")

    write(GRID, tables(1.0))
    checksum = hashlib.sha256((directory / GRID).read_bytes()).hexdigest()
    write(DEVICE, dict(tables(0.75), wall_grid_sha256=checksum))
    mixed_batches = [1, 8, 16, 31]

    def mixed(scale):
        return [[[[scale * (prefill(min(q, CHUNK - b), c) + decode(b)) for _ in history]
                  for c in history] for q in prompts] for b in mixed_batches]

    write(MIXED, dict(meta, wall_grid_sha256=checksum, b=mixed_batches, q=prompts,
                      c=history, t=history, ms=mixed(1.0), device_ms=mixed(0.75)))


def synthetic_requests(workload: str):
    """Each repeated family has a common prefix followed by request-local blocks."""
    rng = Random(23)
    count = 108 if workload == "w1" else 144
    page = PAGE if workload == "w1" else 256
    for window in range(2):
        for i in range(count):
            seq = count * window + i
            family = rng.randrange(9)
            if workload == "w1":
                size = 3072 + 1024 * family + 128 * (i // 9)
            else:
                size = rng.choice([768, 1536, 12_288, 36_864, 57_344]) + rng.randrange(128)
            n = size // page
            shared = n * 3 // 4
            blocks = [f"f{family}:{j}" if j < shared else f"r{seq}:{j}" for j in range(n)]
            record = dict(request_id=f"{workload}-{seq}", input_tokens=size,
                          arrival_ms=window * WINDOW_MS + (i // 6) * WINDOW_MS * 6 // count
                          + (i % 6) * 17, block_hashes=blocks)
            if workload == "w1":
                record.update(output_tokens=rng.randint(12, 68), session_id=f"s{family}",
                              user_id=f"u{family % 5}", affinity_bucket=family)
            yield record


def generate(directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    write_timing(directory / "timing")
    for workload in ("w1", "w2"):
        with (directory / (workload + ".jsonl")).open("w", encoding="utf-8") as dst:
            for row in synthetic_requests(workload):
                dst.write(json.dumps(row) + "\n")


def smoke(directory: Path, workers: int):
    """Exercise the same command-line entry points as a real replay."""
    def run(name, *args):
        subprocess.run([sys.executable, "-m", name, *map(str, args)], check=True)

    for workload in ("w1", "w2"):
        out = directory / workload
        inputs = ["--trace", directory / (workload + ".jsonl"), "--output", out,
                  "--start-ms", 0, "--window-ms", 2 * WINDOW_MS,
                  "--warmup-ms", 6000,
                  "--workers", workers]
        if workload == "w2":
            inputs.extend(["--sample-denominator", 1])
            run("w2.analyze", *inputs)
        run(workload + ".run", *inputs, "--timing-dir", directory / "timing")
        for name in ("metrics.report", workload + ".plot"):
            run(name, "--results", out / "results.json", "--output", out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("artifacts/demo"))
    p.add_argument("--run", action="store_true", help="Also run both matrices, analysis and plots")
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    generate(args.output)
    print(f"Synthetic inputs and illustrative timings written to {args.output}", flush=True)
    if args.run:
        smoke(args.output, args.workers)


if __name__ == "__main__":
    main()

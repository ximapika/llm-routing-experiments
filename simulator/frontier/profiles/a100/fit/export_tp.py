"""TP8 eager AllReduce inputs for the A100 native measured communication backend."""
import csv
import hashlib
import json
from math import isfinite, isclose
from pathlib import Path
from statistics import median
from a100 import ROOT, REVISION, check_device

KEY = ("all_reduce", "tp", 8, False)
BYTES = 4096 * 2


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(test, message):
    if not test:
        raise ValueError(message)


def measurements(raw):
    csv_path, json_path = raw / "tp.csv", raw / "tp.json"
    meta = json.loads(json_path.read_bytes())
    check_device(meta["gpu"])
    ranks, repeats = meta["timings"], meta["rounds"]
    require(len(ranks) == meta["tp"] == 8 and meta["iterations"] >= 16 and repeats >= 5
            and not meta.get("cuda_graph", False) and meta["vllm"] == "0.10.2", "Wrong TP measurement")
    with csv_path.open() as f:
        rows = list(csv.DictReader(f))
    seen, samples = set(), {}
    for row in rows:
        k = row["tokens"]
        require(k not in seen and 1 <= int(k) <= 8192, "Invalid TP token grid")
        seen.add(k)
        size = int(k)*BYTES
        require(int(row["rank_bytes"]) == size and all(len(r[k]) == repeats+1 for r in ranks)
                and all(x > 0 and isfinite(x) for r in ranks for x in r[k]), "Wrong TP event data")
        # First round is a warmup. Use the slowest rank in each measured round.
        times = [max(rank[k][i] for rank in ranks) for i in range(1, repeats+1)]
        require(all(isclose(float(row[field]), value, abs_tol=1e-10) for field, value in (
            ("allreduce_ms", median(times)), ("total_188_ms", median(times)*188),
            ("min_ms", min(times)), ("max_ms", max(times)))), "TP CSV mismatch")
        samples[size] = [1000 * t for t in times]
    require(all(set(r) == seen for r in ranks), "Missing TP rank results")
    require(min(samples) == BYTES and max(samples) == 8192*BYTES, "Need 1 through 8192 coverage")
    evidence = dict(gpu=meta["gpu"], tp_json_sha256=sha(json_path), tp_csv_sha256=sha(csv_path), points=len(samples),
                    min_tokens=1, max_tokens=8192, bytes_per_token=BYTES, iterations=meta["iterations"],
                    rounds=repeats, source="PyNcclCommunicator.all_reduce; BF16, slowest rank per round",
                    implementation="local TP8 cost adapter using Frontier MeasuredCCBackend._fit/_lookup",
                    domains=["ATTN_TP", "MOE_TP"], cuda_graph=False)
    return samples, evidence

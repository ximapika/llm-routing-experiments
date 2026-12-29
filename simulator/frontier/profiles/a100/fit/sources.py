"""Train-only A100 FULL Decode profiles. The clean and audit logs are never read here."""
from __future__ import annotations

import csv
import hashlib
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import median

from a100 import ROOT, ENGINE, check_device
import export_tp as cc
from export_tp import sha, require, BYTES

CAPTURE = [1, 2, 4, 8, 16, 24, 32]
MODEL = "Qwen3-235B-A22B"
CPU = "cpu_overheads_kernel_only.csv"
KEY = ("all_reduce", "tp", 8, True)


def padded(batch):
    return next(n for n in CAPTURE if n >= batch)


def read(path):
    return json.loads(path.read_bytes())


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")


def verify_frontier(source):
    """Pin Python source, even when the checkout was unpacked without .git."""
    require((source/"frontier/simulator.py").is_file(), "Missing Frontier source")
    digest = hashlib.sha256()
    files = sorted((source/"frontier").rglob("*.py"))
    for file in files:
        digest.update((str(file.relative_to(source))+"\0"+sha(file)+"\n").encode())
    # Also verified independently against the pinned codeload archive.
    require(len(files) == 577 and
            digest.hexdigest() == "04a4ec767ceeca68bd11a45c102e34e6c8a0228857c40409f3e294da7e8d3425",
            f"Unexpected Python source tree for Frontier {cc.REVISION}")
    return digest.hexdigest()


def graph_tp(raw):
    """Verify all ranks and regenerate the quantile summary from per-rank observations."""
    raw_data, slim = raw/"tp.json", raw/"tp.csv"
    meta = read(raw_data)
    ranks = meta["timings"]
    check_device(meta["gpu"])
    require(meta["cuda_graph"] is True and meta["vllm"] == "0.10.2"
            and meta["tp"] == len(ranks) == 8 and meta["iterations"] == 32 and meta["rounds"] == 9,
            "Unexpected graph TP benchmark")
    with slim.open() as f:
        table = list(csv.DictReader(f))
    require([int(r["tokens"]) for r in table] == CAPTURE and
            all(set(rank) == set(map(str, CAPTURE)) for rank in ranks), "Graph capture sizes")
    samples = {}
    for r in table:
        k = r["tokens"]
        require(int(r["rank_bytes"]) == int(k)*BYTES and
                all(len(rank[k]) == 10 and all(0 < v and isfinite(v) for v in rank[k]) for rank in ranks),
                "Graph TP rank sample")
        values = [max(rank[k][i] for rank in ranks) for i in range(1, 10)]
        require(all(isclose(float(r[name]), value, abs_tol=1e-10) for name, value in (
                ("allreduce_ms", median(values)), ("total_188_ms", 188*median(values)),
                ("min_ms", min(values)), ("max_ms", max(values)))), f"Graph TP inconsistency {k}")
        samples[int(k)*BYTES] = [1000*t for t in values]
    if raw.name=="custom_tp":
        require(meta["registered"] and meta["implementation"]=="custom_all_reduce"
                and meta["provider"]=="CustomAllreduce.custom_all_reduce"
                and meta["capture_sizes"]==CAPTURE and meta["tp_csv_sha256"]==sha(slim)
                and meta["collector_sha256"]==ENGINE["collectors"]["custom_tp.py"],"Wrong graph implementation")
        proofs=meta["rank_proofs"]
        require(len(proofs)==8 and all(p["rank"]==i and p["fully_connected"] and not p["disabled"]
                and p["graph_addresses"]==224 and p["registered_calls"]=={str(n):32 for n in CAPTURE}
                and p["verified_replays"]==70 and p["outputs_checked"]==2240 for i,p in enumerate(proofs)),
                "No graph registration or invalid reduction on at least one rank")
        return samples, dict(gpu=meta["gpu"],tp_json_sha256=sha(raw_data),tp_csv_sha256=sha(slim),
            collector_sha256=meta["collector_sha256"],bytes_per_token=BYTES,capture_sizes=CAPTURE,
            rounds=9,iterations=32,cuda_graph=True,source=meta["provider"],
            implementation=meta["implementation"],registered=True)
    raise ValueError("Expected registered custom all-reduce data")


def measured_backend(pred, raw, info):
    """Feed checked rank data into Frontier's measured backend, without extrapolation."""
    from frontier.cc_backend.backends.measured_cc_backend import MeasuredCCBackend
    from frontier.cc_backend.cc_backend_config import MeasuredCCBackendConfig
    from frontier.types import ClusterType

    captured, graph_info = graph_tp(raw)
    eager, eager_info = cc.measurements(ROOT/"tp")
    require(graph_info["gpu"] == eager_info["gpu"] == info["device_name"],
            "TP measurements must match the GPU in the full decode training run")
    runtime=info["profile_inputs"]["cpu_overhead_kernel_only"]["runtime_versions"]
    for folder,record in ((raw,graph_info),(ROOT/"tp", eager_info)):
        meta=read(folder/"tp.json")
        require(meta["torch"]==info["profile_inputs"]["cpu_overhead_kernel_only"]["pytorch_build"]
                and meta["cuda"]==runtime["torch_cuda"], "TP and decode measurements use different runtimes")
        record.update(torch=meta["torch"],cuda=meta["cuda"])
    samples = {KEY:captured, cc.KEY:eager}
    graph_impl=graph_info.get("implementation","pynccl_allreduce")

    class TP8(MeasuredCCBackend):
        def _load_curves(self):
            # Two independently measured collectives. _fit and
            # prediction use the native measured curves, without a summary re-export.
            return self._fit(samples, {cc.KEY:{"pynccl_allreduce"}, KEY:{graph_impl}}), {}

        def _curve_key(self, alias, implementation, num_devices, comm_domain, cuda_graph=None):
            # In this EP1 TP8 model both TP domains share the exact same group.
            require(alias == "allreduce" and num_devices == 8 and
                    comm_domain in ("ATTN_TP","MOE_TP") and isinstance(cuda_graph,bool),
                    f"Unexpected collective {alias} {num_devices} {comm_domain} {cuda_graph}")
            return super()._curve_key(alias, implementation, num_devices, "ATTN_TP", cuda_graph)

    config = MeasuredCCBackendConfig(summary_csv_path=str(raw/"tp.csv"))
    backend = TP8(config, ClusterType.MONOLITHIC, "a100", "a100_dgx", 8,
                  vllm_spec=pred._cc_backend._vllm_spec)
    for key,record in [(KEY,graph_info),(cc.KEY,eager_info)]:
        record["curve"] = backend._curves[key].describe()
        for size, values in samples[key].items():
            for domain in ("ATTN_TP","MOE_TP"):
                ms = backend.predict_allreduce(size, 8, comm_domain=domain, cuda_graph=key[-1])
                require(isclose(ms, median(values)/1000), f"Measured CC mismatch {domain} {key} {size}")
    info.update(cc_backend="MeasuredCCBackend", cc_input=f"TP8 eager PyNcclCommunicator, graph {graph_impl}",
                cc_domains=["ATTN_TP", "MOE_TP"], graph_tp=graph_info, eager_tp=eager_info)
    return backend



def graph_cpu():
    """Use the already reduced, admitted graph CPU table from the measured training cohort."""
    folder = ROOT/"cpu"
    pointer = read(folder/"current.cpu_overhead")
    manifest = read(folder/pointer["manifest_relpath"])
    parent = manifest["provenance"]
    require(parent["declared_instrumentation"]["engine_fingerprint"] == ENGINE["engine_fingerprint"],
            "Wrong graph CPU instrument")
    check_device(ENGINE["device_name"], ENGINE["device_capability"])
    with (folder/CPU).open() as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == 32 and {int(r["batch_size"]) for r in rows} == set(range(1,33))
            and all(r["measurement_type"] == "KERNEL_ONLY" and r["model_name"] == MODEL and
                    int(r["tensor_parallel_degree"])==8 and int(r["num_decode_tokens"])==int(r["batch_size"])
                    and int(r["num_steps"])==12 for r in rows), "Incomplete graph CPU coverage")
    return dict(sha256=sha(folder/CPU), manifest_sha256=pointer["manifest_sha256"],
                device_name=ENGINE["device_name"], device_capability=ENGINE["device_capability"],
                pytorch_build=ENGINE["runtime_versions"]["torch"], rows=len(rows), decoded_steps=384)

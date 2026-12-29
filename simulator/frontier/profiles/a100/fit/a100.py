"""Bind local Frontier A100 generations to the native predictor, without fallback."""
from __future__ import annotations

import os
import re
from pathlib import Path

import json

# The launcher verifies the complete portable snapshot before importing this module.
ROOT = Path(os.environ["FRONTIER_A100_INPUTS"]).resolve()
ENGINE = json.loads((ROOT/"engine.json").read_bytes())
REVISION = "6bf5e3412b0af26a3df3b78947fc60a70b3db8b2"


def check_device(name, capability=None):
    """The device in this collection is the 80 GB A100 SXM4, compute capability 8.0."""
    expected = "NVIDIA A100-SXM4-80GB"
    if (not isinstance(name, str) or
            not re.fullmatch(r"(?:NVIDIA[ _-])?A100(?:[ _-](?:SXM4?|PCIE|80GB|80G|PG506))*", name, re.I)
            or name != expected
            or (capability is not None and str(capability) != "8.0")):
        raise ValueError(f"Unsupported GPU {name!r}, SM {capability!r}, expected {expected} SM80")
    return name


MODEL = "Qwen3-235B-A22B"
VERSION = "v0.10.2"
COMPUTE = {"atten": "attention_combined", "linear_op": "linear_op", "moe": "moe"}
METHODS = (("cuda_event", ""), ("record_function", "_kernel_only"))


def profile_inputs(root: Path) -> dict[str, Path]:
    """Each Frontier publication replaces current.<family> in its own directory."""
    inputs = {}
    for method, suffix in METHODS:
        directory = root / method / "compute" / "a100" / MODEL
        for key, stem in COMPUTE.items():
            pointer = directory / ("current.attention" if key == "atten" else "current." + key)
            if not pointer.is_file():
                raise ValueError(f"Missing Frontier generation pointer {pointer}")
            inputs[key + suffix] = directory / f"{stem}{suffix}.csv"
    for key, name in (("cpu_overhead", "cpu_overheads.csv"), ("kernel_gap", "kernel_gap.csv")):
        pointers = list((root/("cpu" if key == "cpu_overhead" else "gap")).rglob("current." + key))
        if len(pointers) != 1:
            raise ValueError(f"Expected exactly one current.{key} under {root}, got {pointers}")
        inputs[key] = pointers[0].with_name(name)
    return inputs


def _check_record(entry, key, root):
    from frontier.provenance.generation import resolve_current_generation
    from frontier.provenance.uniformity import normalize_sku_token

    family = key.removesuffix("_kernel_only")
    family = "attention" if family == "atten" else family
    if (entry.producer_family != family or entry.route != "staged_generation"
            or entry.verification_status != "verified" or entry.vllm_version_label != VERSION
            or not entry.resolved_path.is_relative_to(root)):
        raise ValueError(f"Expected a verified {VERSION} {family} generation at {entry.requested_path}")
    current = resolve_current_generation(entry.requested_path.parent, family)
    if not current or current[2] != entry.manifest_sha256 or current[0].provenance.model_name != MODEL:
        raise ValueError(f"Missing or mismatched {MODEL} manifest at {entry.requested_path}")
    # CPU overhead is reduced offline. Its receipt carries the device of the
    # parent vLLM probe, while platform identifies the reduction itself.
    sku = normalize_sku_token(entry.device_sku)
    platform = "cpu" if family == "cpu_overhead" else "cuda"
    if (sku != "a100" or entry.platform != platform or
            {normalize_sku_token(n) for n in entry.device_names} != {"a100"}):
        raise ValueError(f"Expected A100 GPU receipts at {entry.requested_path}, got {entry.device_names}")
    for device in entry.device_names:
        check_device(device)
    if family == "cpu_overhead" and entry.executed_provider != "vllm_cpu_probe":
        raise ValueError(f"Expected a vllm_cpu_probe reduction at {entry.requested_path}")


def _check_rows(data, key, path):
    tp = "tensor_parallel_degree" if key == "cpu_overhead" else "num_tensor_parallel_workers"
    rows = data.loc[data[tp] == 8]
    if rows.empty:
        raise ValueError(f"Missing TP8 measurements at {path}")
    if key == "kernel_gap":
        if not {"eager", "cuda_graph"}.issubset(rows["execution_mode"]):
            raise ValueError(f"Missing TP8 eager or CUDA graph kernel gap at {path}")
        return rows
    expected = {"profiling_precision": "BF16",
                "measurement_type": "KERNEL_ONLY" if key.endswith("_kernel_only") else "CUDA_EVENT"}
    if key == "cpu_overhead":
        expected.update(model_name=MODEL, cpu_overhead_source="vllm_cpu_probe")
        if not rows["forward_launch_median"].notna().all():
            raise ValueError(f"Missing forward-launch measurements at {path}")
    else:
        expected.update(quant_signature="none")
        if key.startswith("moe"):
            expected.update(num_experts=128, router_topk=8, expert_parallel_size=1)
        if key.startswith("atten") and not rows["is_true_mixed_batch"].eq(True).any():
            raise ValueError(f"Expected mixed-batch attention measurements at {path}")
    for column, value in expected.items():
        if not rows[column].eq(value).all():
            raise ValueError(f"Expected {column}={value} in TP8 rows of {path}")
    return rows


def verify_inputs(snapshot, inputs, root):
    """Verify the exact snapshot that Simulator will reuse and record portable digests."""
    from frontier.utils.admitted_io import read_admitted_csv

    admitted = {entry.requested_path for entry in snapshot.entries}
    expected = set(inputs.values())
    if admitted != expected:
        raise ValueError(f"Unexpected A100 profiling inputs: missing={expected-admitted}, extra={admitted-expected}")
    records = {}
    columns = {"num_tensor_parallel_workers", "tensor_parallel_degree", "execution_mode",
               "model_name", "profiling_precision", "measurement_type", "quant_signature",
               "is_true_mixed_batch", "max_model_len", "expert_parallel_size", "num_experts",
               "router_topk", "cpu_overhead_source", "forward_launch_median"}
    attention_limits = []
    for key, path in inputs.items():
        entry = snapshot.lookup(path)
        _check_record(entry, key, root)
        data = read_admitted_csv(path, snapshot=snapshot, usecols=columns.__contains__)
        rows = _check_rows(data, key, path)
        record = dict(path=str(path.relative_to(root)), sha256=entry.sha256,
                      generation_id=entry.generation_id, manifest_sha256=entry.manifest_sha256,
                      provenance_sha256=entry.provenance_sha256, device_names=entry.device_names,
                      device_sku=entry.device_sku, provider=entry.executed_provider,
                      runtime_versions=dict(entry.runtime_versions), tp8_rows=len(rows))
        if key.startswith("atten"):
            record["max_model_len"] = int(rows["max_model_len"].max())
            record["mixed_rows"] = int(rows["is_true_mixed_batch"].eq(True).sum())
            attention_limits.append(record["max_model_len"])
        records[key] = record
        print("Verified", key, len(rows), "TP8 rows,", entry.sha256)
    return dict(gpu="A100", profile_inputs=records, measured_attention_max_len=min(attention_limits),
                vllm_version=VERSION, profiling_precision="BF16", network_device="a100_dgx",
                cc_backend="analytical", two_stream_eager_pricing=True)

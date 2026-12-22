"""CPU fitting worker for simulator.frontier.export. Runs with the upstream package on sys.path."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from random import Random
import sys

CHUNK = 8192
MAX_KV = 163840
IDLE_MS = 500


def predictor(source: Path):
    # Frontier verifies profiling paths relative to its checkout. Keep its
    # fitted model cache and metrics in the caller's temporary directory.
    work = Path.cwd()
    sys.path.insert(0, str(source))
    from frontier import config
    if not Path(config.__file__).resolve().is_relative_to(source):
        raise ImportError("Expected frontier.config from the selected source tree")
    from frontier.types import ClusterType
    from frontier.utils.random import set_seeds
    os.chdir(source)

    # The native configuration parser reads sys.argv. The generator is required
    # at initialization, but the simulation loop is never run.
    sys.argv = ["frontier.main", *"""
        --simulation_mode online --sys_arch co-location --vllm_version v0.10.2
        --log_level warning --cc_backend_config_type analytical
        --cluster_config_num_replicas 1 --replica_config_model_name Qwen3-235B-A22B
        --replica_config_device h200 --replica_config_network_device h200_dgx
        --replica_config_attn_tensor_parallel_size 8 --replica_config_moe_tensor_parallel_size 8
        --replica_config_moe_expert_parallel_size 1 --replica_config_num_pipeline_stages 1
        --replica_config_total_expert_num 128 --replica_config_router_topk 8
        --replica_config_moe_routing_distribution_type balanced --replica_config_moe_routing_seed 42
        --replica_scheduler_config_type vllm_v1 --decode_cuda_graph_mode none
        --vllm_v1_scheduler_config_enable_chunked_prefill
        --request_generator_config_type synthetic --synthetic_request_generator_config_num_requests 4
        --length_generator_config_type fixed --fixed_request_length_generator_config_prefill_tokens 256
        --fixed_request_length_generator_config_decode_tokens 16
        --interval_generator_config_type poisson --poisson_request_interval_generator_config_qps 1.0
        --no-random_forrest_execution_time_predictor_config_enable_dummy_mode
        --random_forrest_execution_time_predictor_config_num_estimators 16
        --random_forrest_execution_time_predictor_config_max_depth 12
        --random_forrest_execution_time_predictor_config_min_samples_split 2
        --random_forrest_execution_time_predictor_config_k_fold_cv_splits 2
        --random_forrest_execution_time_predictor_config_num_training_job_threads 1
        --no-metrics_config_store_frontier_stage_batch_ledger
        --no-metrics_config_store_plots --no-metrics_config_enable_chrome_trace
        --no-metrics_config_write_json_trace
    """.split(),
        "--vllm_v1_scheduler_config_max_tokens_in_batch", str(CHUNK),
        "--vllm_v1_scheduler_config_max_model_len", str(MAX_KV),
        "--metrics_config_cache_dir", str(work / "cache"),
        "--metrics_config_output_dir", str(work / "outputs"),
    ]
    cfg = config.SimulationConfig.create_from_cli_args()
    set_seeds(cfg.seed)
    cfg.pin_admission_snapshot()
    from frontier.simulator import Simulator
    fitted = Simulator(cfg)._predictors[ClusterType.MONOLITHIC]
    if fitted._model_config.num_layers != 94 or fitted._enable_dummy_mode:
        raise ValueError("Expected the fitted 94-layer Qwen3 MoE predictor")
    return fitted


def step(pred, q, c, b=0, t=0, idle=False):
    """Return (wall ms, device ms) for one prefill chunk and/or b decoders.

    q and c are new and cached prefill tokens. Distribute the t prior decode
    tokens evenly across b one-token requests. No actual request data is used.
    """
    from frontier.entities import Batch, Request
    from frontier.types import ClusterType

    contexts = [c] if q else []
    widths = [q] if q else []
    if b:
        contexts.extend(t // b + int(i < t % b) for i in range(b))
        widths.extend([1] * b)
    requests = [Request(0.0, n + w, 5, num_processed_tokens=n)
                for n, w in zip(contexts, widths, strict=True)]
    batch = Batch(0, requests, widths, is_moe=True, num_context_tokens=contexts,
                  request_is_decoding=([False] if q else []) + [True] * b)
    batch.engine_idle_time = IDLE_MS / 1000 if idle else 0.0
    stage = pred.predict_stage_execution_time(
        batch, 0, ClusterType.MONOLITHIC, num_layers=1, layer_id=0)
    # With balanced expert routing and EP1, each decoder layer has equal work.
    device = stage.get_single_layer_block_time() * pred._model_config.num_layers
    wall = device + stage._owner_cpu_overhead_ms() + stage.forward_launch_stall_time(device / 1000) * 1000
    if not 0 < device <= wall < math.inf:
        raise ArithmeticError((q, c, b, t, idle, device, wall))
    return wall, device


def pure_grids(pred, meta):
    # Decode uses total KV across requests. Prefill has one prompt per step.
    q = [1, 8, 16, 32] + list(range(64, CHUNK + 1, 64))
    c = [0, 1024, 2048, 3072] + list(range(4096, MAX_KV + 1, 4096))
    batches = list(range(1, 33))
    total = [2**i for i in range(5, 16)] + [i * 65536 for i in range(1, 81)]
    wall, device = [
        dict(meta, decode=dict(batch=batches, total_kv=total), prefill=dict(q=q, c=c))
        for _ in range(2)
    ]
    device["kind"] = "device"

    def fill(mode, key, rows):
        wall[mode][key], device[mode][key] = [], []
        for row in rows:
            w, d = zip(*row)
            wall[mode][key].append([round(x, 9) for x in w])
            device[mode][key].append([round(x, 9) for x in d])
        print("Grid ready:", mode, key)

    fill("decode", "ms", ([step(pred, 0, 0, b, t) for t in total] for b in batches))
    for key in ("ms", "idle_ms"):
        fill("prefill", key, ([step(pred, n, k, idle=key == "idle_ms") for k in c] for n in q))
    return wall, device


def mixed_grid(pred, meta):
    bs = [1, 2, 4, 8, 16, 24, 31]
    # Densify near the transition from host- to device-limited steps.
    # The final q coordinate means q + b == CHUNK, not q == CHUNK.
    qs = ([1, 8, 16, 32, 64, 128, 256, 384]
          + list(range(512, 1024, 64)) + list(range(1024, 2048, 128))
          + list(range(2048, 3841, 256)) + [3968, 4096, 5120, 6144, 7168, CHUNK])
    cs = [0, 1024, 4096, 8192, 16384, 24576, 32768, 49152, 65536, 81920, 98304, 131072, MAX_KV]
    ts = [1, 1024, 4096, 16384, 32768, 65536, 98304, 131072, MAX_KV]
    grid = dict(meta, kind="mixed", b=bs, q=qs, c=cs, t=ts, ms=[], device_ms=[])
    for b in bs:
        rows = [[[step(pred, min(q, CHUNK - b), c, b, b * t) for t in ts] for c in cs] for q in qs]
        for col, field in enumerate(("ms", "device_ms")):
            grid[field].append([[[round(r[col], 9) for r in row] for row in block] for block in rows])
        print("Mixed grid ready, b =", b)
    return grid


def validate(pred, directory):
    # Exercise the real reader, including the full-budget endpoint, against
    # native predictions for 300 shapes. This measures interpolation error only.
    from simulator.frontier.time import FrontierTime, timing_metadata
    from simulator.efficiency import Meter

    timing_metadata(directory)
    clock = FrontierTime(timing_dir=directory)
    Meter(clock)
    rng = Random(8193)
    errors = {"wall": [], "device": []}
    for b in (1, 2, 3, 5, 7, 10, 14, 19, 26, 31):
        widths = ([rng.randrange(1, 2048) for _ in range(5)]
                  + [rng.randrange(2048, CHUNK - b) for _ in range(4)] + [CHUNK - b])
        for q in widths:
            for limit in (4096, 32768, MAX_KV):
                c = rng.randrange(min(MAX_KV - q, limit))
                total = rng.randrange(128 * b, limit * b)
                native = step(pred, q, c, b, total)
                estimated = clock.mixed_ms(q, c, b, total)
                for key, exact, approx in zip(errors, native, estimated, strict=True):
                    errors[key].append(100 * abs(approx / exact - 1))
    for kind, values in errors.items():
        values.sort()
        stats = [values[math.ceil(len(values) * p) - 1] for p in (.5, .9, .99, 1)]
        print(kind, len(values), "mixed probes, p50/90/99/max absolute relative error (%)", stats)
        if not all(error <= 5 for error in values):
            raise ArithmeticError(f"Mixed {kind} interpolation exceeds 5% on validation probes")


def export(source: Path, directory: Path, revision: str):
    pred = predictor(source)
    # Import the replay reader only after Frontier is initialized.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from simulator.frontier.time import GRID, DEVICE, MIXED

    meta = dict(frontier_commit=revision, model="Qwen3-235B-A22B", gpu="H200",
                tp=8, pp=1, ep=1, layers=pred._model_config.num_layers, time_unit="ms",
                measured_attention_max_len=4096, idle_threshold_ms=IDLE_MS, chunk=CHUNK)
    wall, device = pure_grids(pred, meta)
    mixed = mixed_grid(pred, meta)

    def encode(data):
        return (json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n").encode()

    raw = encode(wall)
    (directory / GRID).write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    for name, data in ((DEVICE, device), (MIXED, mixed)):
        data["wall_grid_sha256"] = digest
        (directory / name).write_bytes(encode(data))
    validate(pred, directory)


if __name__ == "__main__":
    export(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])

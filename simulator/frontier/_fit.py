"""CPU fitting worker for simulator.frontier.export. Runs with the upstream package on sys.path."""
from __future__ import annotations

import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
from random import Random
import sys

CHUNK = 8192
MAX_KV = 163840
IDLE_MS = 500


def predictor(source: Path, h20_profiles: Path | None = None, *, details=None):
    # Frontier verifies profiling paths relative to its checkout. Keep its
    # fitted model cache and metrics in the caller's temporary directory.
    work = Path.cwd()
    sys.path.insert(0, str(source))
    from frontier import config
    if not Path(config.__file__).resolve().is_relative_to(source):
        raise ImportError("Expected frontier.config from the selected source tree")
    from frontier.types import ClusterType
    from frontier.utils.random import set_seeds
    device = "h200"
    inputs = {}
    if h20_profiles is not None:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from simulator.frontier.h20 import profile_inputs, verify_inputs

        device = "h20"
        inputs = profile_inputs(h20_profiles)
    os.chdir(source)

    # The native configuration parser reads sys.argv. The generator is required
    # at initialization, but the simulation loop is never run.
    sys.argv = ["frontier.main", *"""
        --simulation_mode online --sys_arch co-location --vllm_version v0.10.2
        --log_level warning --cc_backend_config_type analytical
        --cluster_config_num_replicas 1 --replica_config_model_name Qwen3-235B-A22B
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
        "--replica_config_device", device,
        "--replica_config_network_device", device + "_dgx",
        "--vllm_v1_scheduler_config_max_tokens_in_batch", str(CHUNK),
        "--vllm_v1_scheduler_config_max_model_len", str(MAX_KV),
        "--metrics_config_cache_dir", str(work / "cache"),
        "--metrics_config_output_dir", str(work / "outputs"),
    ]
    for key, path in inputs.items():
        sys.argv.extend([f"--random_forrest_execution_time_predictor_config_{key}_input_file", str(path)])
    cfg = config.SimulationConfig.create_from_cli_args()
    set_seeds(cfg.seed)
    snapshot = cfg.pin_admission_snapshot()
    if h20_profiles is not None:
        replica = cfg.get_clusters()[ClusterType.MONOLITHIC].replica_config
        if (replica.device, replica.network_device) != ("h20", "h20_dgx"):
            raise ValueError("Expected Frontier H20 with H20_DGX")
        verified = verify_inputs(snapshot, inputs, h20_profiles)
        if details is not None:
            details.update(verified)
    from frontier.simulator import Simulator
    fitted = Simulator(cfg)._predictors[ClusterType.MONOLITHIC]
    if fitted._model_config.num_layers != 94 or fitted._enable_dummy_mode:
        raise ValueError("Expected the fitted 94-layer Qwen3 MoE predictor")
    if not fitted._two_stream_eager_pricing:
        raise ValueError("Expected Frontier two-stream eager pricing")
    if h20_profiles is not None:
        if fitted._kernel_gap_ms is None:
            raise ValueError("Frontier did not load the measured H20 kernel gaps")
        if details is not None:
            details["kernel_gap_ms"] = fitted._kernel_gap_ms
        print("Frontier kernel gaps (ms):", fitted._kernel_gap_ms)
    print("Frontier predictor ready:", device, "TP8, two-stream eager pricing")
    return fitted


def step(pred, q, c, b=0, t=0, idle=False, *, full_stage=False):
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
    layers = pred._model_config.num_layers
    stage = pred.predict_stage_execution_time(
        batch, 0, ClusterType.MONOLITHIC, num_layers=layers if full_stage else 1, layer_id=0)
    # With balanced expert routing and EP1, each decoder layer has equal work.
    # full_stage lets diagnostics also account for Frontier's stage-owned work.
    device = stage.model_time_ms if full_stage else stage.get_single_layer_block_time() * layers
    wall = device + stage._owner_cpu_overhead_ms() + stage.forward_launch_stall_time(device / 1000) * 1000
    if not 0 < device <= wall < math.inf:
        raise ArithmeticError((q, c, b, t, idle, device, wall))
    return wall, device


def _device_block(first):
    return [round(step(_anchor_predictor, n, 0)[1], 9)
            for n in range(first, min(first + 256, CHUNK + 1))]


def integer_rows(pred):
    # Compute one reference device price for every total token count. This
    # preserves the MoE tile transitions independently of attention context.
    global _anchor_predictor
    _anchor_predictor = pred
    workers = min(int(os.environ.get("FRONTIER_TABLE_WORKERS", "5")), os.cpu_count() or 1)
    keys = range(1, CHUNK + 1, 256)
    if workers < 2 or "fork" not in mp.get_all_start_methods():
        return [v for start in keys for v in _device_block(start)]
    with mp.get_context("fork").Pool(workers) as pool:
        result = []
        for values in pool.imap(_device_block, keys):
            result.extend(values)
            if len(result) % 1024 == 0:
                print("Integer device prices ready:", len(result))
        return result


def host_rows(pred, b, idle=False):
    """Evaluate the pinned Frontier forests in batches, retaining exact rows.

    Only TP8 PP1 synchronous CPU overhead is supported. These are the inputs to
    OverheadTime.simulated_total_time and forward_launch_stall_time. The export
    compares the resulting wall time with native step() at every sparse knot.
    """
    import numpy as np
    import pandas as pd
    columns = ["batch_size", "num_prefill_tokens", "num_decode_tokens",
               "pipeline_stage_id", "engine_idle_ms"]
    edge = IDLE_MS if idle else 0
    features = pd.DataFrame(dict(zip(columns, [float(b+1), np.arange(1, CHUNK-b+1, dtype=float),
                                               float(b), 0., float(edge)])))
    owner = ("schedule", "sampler_e2e", "prepare_inputs_e2e", "process_model_outputs", "ray_comm_time")
    launch = ("forward_launch", "forward_drain")
    terms = {}
    with pred._temporary_measurement_type(pred._step_measurement_type):
        for key in owner + launch:
            record = pred._operator_costs._predictions[key]
            if list(record["_feature_names"]) != columns or not record.get("_on_demand_prediction"):
                raise ValueError(f"Unexpected Frontier CPU model for {key}")
            values = record["_model"].predict(features)
            for (size, q, decode, stage, idle_ms), exact in record["_exact_lookup"].items():
                if (size, decode, stage, idle_ms) == (b+1, b, 0, edge) and 1 <= q <= CHUNK-b:
                    values[int(q)-1] = exact
            if not (np.isfinite(values).all() and (values >= 0).all()):
                raise ArithmeticError(f"Invalid CPU times for {key}")
            terms[key] = values
    return tuple(sum(terms[k] for k in group) for group in (owner, launch))


def refine_h20(wall, device, mixed, prices, pred):
    """Interpolate residual device times, keeping exact integer host features."""
    import numpy as np
    p, d = wall["prefill"], device["prefill"]
    widths = list(range(1, CHUNK + 1))
    base = np.asarray(prices)
    for key in ("ms", "idle_ms"):
        # Materialize dense q rows for the existing Python and C++ readers.
        prior = np.asarray(d[key])
        change = prior - prior[:, :1]
        cpu, host = host_rows(pred, 0, key == "idle_ms")
        delta = np.array([np.interp(widths, d["q"], col) for col in change.T]).T
        dev = base[:, None] + delta
        full = cpu[:, None] + np.maximum(dev, host[:, None])
        if not (np.isfinite(full).all() and (full >= dev).all() and (dev > 0).all()):
            raise ArithmeticError("Invalid H20 prefill table")
        idx = np.asarray(d["q"]) - 1
        if not (np.allclose(prior, dev[idx], rtol=0, atol=1e-6) and
                np.allclose(p[key], full[idx], rtol=0, atol=1e-6)):
            raise ArithmeticError("Native prefill knot mismatch")
        p[key], d[key] = np.round(full, 9).tolist(), np.round(dev, 9).tolist()
    p["q"] = d["q"] = widths
    raw = np.asarray(mixed["device_ms"])
    reference = np.asarray([[prices[min(q+b, CHUNK)-1] for q in mixed["q"]] for b in mixed["b"]])
    mixed["device_delta_ms"] = np.round(raw - reference[:, :, None, None], 9).tolist()
    mixed["device_base_ms"] = prices
    mixed["host"] = []
    for b in range(1, 32):
        cpu, host = host_rows(pred, b)
        if b in mixed["b"]:
            i = mixed["b"].index(b)
            for j, q in enumerate(mixed["q"]):
                n = min(q, CHUNK - b) - 1
                if not np.allclose(cpu[n] + np.maximum(host[n], raw[i,j]), mixed["ms"][i][j],
                                   rtol=0, atol=1e-6):
                    raise ArithmeticError(f"Native mixed knot mismatch b={b} q={q}")
        # Run-length encode equal price pairs only. No interpolation across q.
        last = np.nonzero(np.r_[(np.diff(cpu) != 0) | (np.diff(host) != 0), True])[0]
        mixed["host"].append(dict(q_end=(last+1).tolist(), owner_ms=np.round(cpu[last], 9).tolist(),
                                  launch_drain_ms=np.round(host[last], 9).tolist()))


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

    digests = timing_metadata(directory)
    clock = FrontierTime(timing_dir=directory)
    Meter(clock)
    rng = Random(8193)
    errors = {"wall": [], "device": []}
    probes = []
    for b in (1, 2, 3, 5, 7, 10, 14, 19, 26, 31):
        widths = ([rng.randrange(1, 2048) for _ in range(5)]
                  + [rng.randrange(2048, CHUNK - b) for _ in range(4)] + [CHUNK - b])
        for q in widths:
            for limit in (4096, 32768, MAX_KV):
                c = rng.randrange(min(MAX_KV - q, limit))
                total = rng.randrange(128 * b, limit * b)
                native = step(pred, q, c, b, total)
                estimated = clock.mixed_ms(q, c, b, total)
                probe = dict(q=q, c=c, batch=b, total_kv=total)
                for key, exact, approx in zip(errors, native, estimated, strict=True):
                    errors[key].append(100 * abs(approx / exact - 1))
                    probe[key] = dict(native_ms=exact, interpolated_ms=approx, error_pct=errors[key][-1])
                probes.append(probe)
    summary = {}
    for kind, values in errors.items():
        values.sort()
        stats = [values[math.ceil(len(values) * p) - 1] for p in (.5, .9, .99, 1)]
        summary[kind] = dict(zip(("p50", "p90", "p99", "max"), stats, strict=True))
        print(kind, len(values), "mixed probes, p50/90/99/max absolute relative error (%)", stats)
        print("Worst", kind, "probe:", max(probes, key=lambda p: p[kind]["error_pct"]))
    if any(not error <= 5 for values in errors.values() for error in values):
        raise ArithmeticError("Mixed interpolation exceeds 5% on validation probes")
    if clock.gpu == "H20":
        report = dict(**digests, gpu=clock.gpu, seed=8193, max_allowed_pct=5,
                      mixed_absolute_relative_error_pct=summary, mixed_probes=probes)
        (directory / "frontier_validation.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


def export(source: Path, directory: Path, revision: str, h20_profiles: Path | None = None):
    details = {}
    pred = predictor(source, h20_profiles, details=details)
    # Import the replay reader only after Frontier is initialized.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from simulator.frontier.time import GRID, DEVICE, MIXED

    meta = dict(frontier_commit=revision, model="Qwen3-235B-A22B", gpu="H20" if h20_profiles else "H200",
                tp=8, pp=1, ep=1, layers=pred._model_config.num_layers, time_unit="ms",
                measured_attention_max_len=4096, idle_threshold_ms=IDLE_MS, chunk=CHUNK)
    meta.update(details)
    anchors = integer_rows(pred) if h20_profiles is not None else None
    wall, device = pure_grids(pred, meta)
    mixed = mixed_grid(pred, meta)
    if anchors is not None:
        refine_h20(wall, device, mixed, anchors, pred)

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
    export(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]) if len(sys.argv) > 4 else None)

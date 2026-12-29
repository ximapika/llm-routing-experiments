"""A100 TP8 native per-iteration Frontier prediction. No simulator timing tables."""
from __future__ import annotations

from dataclasses import replace
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sources
from sources import cc, require, CAPTURE, CPU, ROOT


def stage_for(pred, q, c, contexts=(), idle=False, *, full_stage=True):
    """Build an actual native stage, retaining real per-request context lengths."""
    from frontier.entities import Batch, Request
    from frontier.types import ClusterType

    b = len(contexts)
    if q < 0 or c < 0 or q+b > 8192 or not 1 <= int(bool(q))+b <= 32:
        raise ValueError((q,c,b))
    prior = ([c] if q else []) + list(contexts)
    widths = ([q] if q else []) + [1]*b
    requests = [Request(0., n+w, 5, num_processed_tokens=n)
                for n,w in zip(prior, widths, strict=True)]
    batch = Batch(0, requests, widths, is_moe=True, num_context_tokens=prior,
                  request_is_decoding=([False] if q else []) + [True]*b)
    batch.engine_idle_time = 0.5 if idle else 0.
    batch.decode_cuda_graph_metadata = pred._a100_policy._build_decode_cuda_graph_metadata(batch)
    return pred.predict_stage_execution_time(
        batch, 0, ClusterType.MONOLITHIC,
        num_layers=pred._model_config.num_layers if full_stage else 1, layer_id=0)


def predict(pred, q, c, contexts=(), idle=False, *, full_stage=True):
    """Return (wall_ms, device_ms). Full 94-layer model and stage work by default."""
    stage = stage_for(pred, q, c, contexts, idle, full_stage=full_stage)
    device = (stage.model_time_ms if full_stage else
              stage.get_single_layer_block_time()*pred._model_config.num_layers)
    wall = device + stage._owner_cpu_overhead_ms() + stage.forward_launch_stall_time(device/1000)*1000
    if not 0 < device <= wall < math.inf:
        raise ArithmeticError((q,c,contexts,idle,device,wall))
    return wall, device


def step(pred, q, c, b=0, t=0, idle=False, *, full_stage=True):
    """Aggregate convenience form. t is the total decode context before this step."""
    if b < 0 or t < 0 or (not b and t):
        raise ValueError((b,t))
    contexts = [t//b + int(i<t%b) for i in range(b)]
    return predict(pred, q, c, contexts, idle, full_stage=full_stage)


def _policy(pred):
    from frontier.scheduler.replica_scheduler.vllm_v1_iteration_policy import IterationSchedulingPolicy
    from frontier.types import ClusterType
    policy = IterationSchedulingPolicy()
    policy._cluster_type = ClusterType.MONOLITHIC
    policy._cudagraph_capture_sizes = CAPTURE.copy()
    pred._a100_policy = policy
    return pred


def _fit(source, cpu, evidence, info):
    """Match simulator.frontier._fit.predictor, adding graph mode and its CPU path."""
    from frontier import config
    from frontier.types import ClusterType
    from frontier.utils.random import set_seeds
    import a100

    require(Path(config.__file__).resolve().is_relative_to(source), "Wrong Frontier installation")
    root = ROOT/"profiles"
    base_inputs = a100.profile_inputs(root)
    key = "cpu_overhead_kernel_only"
    inputs = {**base_inputs, key:cpu}
    work = Path.cwd()
    os.chdir(source)
    # Frontier needs generator flags to construct a Simulator. Never run its loop.
    # The initial CC instance is discarded before any step is priced.
    sys.argv = ["frontier.main", *"""
        --simulation_mode online --sys_arch co-location --vllm_version v0.10.2
        --log_level warning --cc_backend_config_type analytical
        --cluster_config_num_replicas 1 --replica_config_model_name Qwen3-235B-A22B
        --replica_config_device a100 --replica_config_network_device a100_dgx
        --replica_config_attn_tensor_parallel_size 8 --replica_config_moe_tensor_parallel_size 8
        --replica_config_moe_expert_parallel_size 1 --replica_config_num_pipeline_stages 1
        --replica_config_total_expert_num 128 --replica_config_router_topk 8
        --replica_config_moe_routing_distribution_type balanced --replica_config_moe_routing_seed 42
        --replica_scheduler_config_type vllm_v1 --decode_cuda_graph_mode full_decode_only
        --vllm_v1_scheduler_config_enable_chunked_prefill
        --vllm_v1_scheduler_config_max_tokens_in_batch 8192 --vllm_v1_scheduler_config_max_model_len 163840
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
    """.split(), "--metrics_config_cache_dir", str(work/"cache"),
        "--metrics_config_output_dir", str(work/"outputs"),
        "--cudagraph_capture_sizes", *map(str,CAPTURE)]
    for name,path in inputs.items():
        sys.argv.extend([f"--random_forrest_execution_time_predictor_config_{name}_input_file",str(path)])
    cfg = config.SimulationConfig.create_from_cli_args()
    set_seeds(cfg.seed)
    replica = cfg.get_clusters()[ClusterType.MONOLITHIC].replica_config
    require(list(cfg.cudagraph_capture_sizes) == CAPTURE and
            (replica.device,replica.network_device) == ("a100","a100_dgx"), "Wrong native configuration")

    snapshot = cfg.pin_admission_snapshot()
    require({e.requested_path for e in snapshot.entries} == set(inputs.values()),
            "Missing or unexpected profiling inputs")
    entry = snapshot.lookup(cpu)
    a100._check_record(entry, key, cpu.parent)
    require(entry.sha256 == evidence["sha256"] == sources.sha(cpu) and
            entry.manifest_sha256 == evidence["manifest_sha256"], "Changed FULL CPU generation")
    # Verify the base subset with the project's unmodified eight-input checker.
    # Simulator itself consumes the whole nine-entry admission snapshot.
    other = replace(snapshot, snapshot_digest="",
                    entries=tuple(e for e in snapshot.entries if e.requested_path != cpu))
    info.update(a100.verify_inputs(other, base_inputs, root))
    info["profile_inputs"][key] = dict(evidence, generation_id=entry.generation_id,
        provenance_sha256=entry.provenance_sha256, device_names=entry.device_names,
        device_sku=entry.device_sku, provider=entry.executed_provider,
        runtime_versions=dict(entry.runtime_versions), path="cpu/"+CPU)
    info["snapshot_digest"] = snapshot.snapshot_digest
    info["device_name"] = evidence["device_name"]
    info["device_capability"] = evidence["device_capability"]
    info["profile_checker_sha256"] = sources.sha(Path(a100.__file__))
    info["allreduce_checker_sha256"] = sources.sha(Path(cc.__file__))

    from frontier.simulator import Simulator
    pred = Simulator(cfg)._predictors[ClusterType.MONOLITHIC]
    require(pred._model_config.num_layers == 94 and not pred._enable_dummy_mode and
            pred._two_stream_eager_pricing and pred._kernel_gap_ms and
            not pred._config.skip_cpu_overhead_modeling, "Wrong A100 estimator")
    info["kernel_gap_ms"] = pred._kernel_gap_ms
    return pred


def _check_dispatch(pred, cpu):
    """Confirm that both TP operators get the expected native mode and payload."""
    import csv
    with cpu.open() as stream:
        rows = list(csv.DictReader(stream))
    owners = {int(r["batch_size"]):sum(float(r[k+"_median"]) for k in
              ("schedule","sampler_e2e","prepare_inputs_e2e","process_model_outputs")) +
              float(r["ray_comm_time_mean"]) for r in rows if float(r["engine_idle_ms"]) == 0.}
    require(set(owners)==set(range(1,33)), "Missing busy decode CPU terms")
    backend = pred._cc_backend
    for q,b in [(0,i) for i in range(1,33)] + [(1,0),(1,7),(16,0),(8184,8),(8192,0)]:
        stage = stage_for(pred, q, 0, [2048]*b, full_stage=False)
        first = stage._first_layer()
        mode = "CUDA_EVENT" if q else "KERNEL_ONLY"
        require(pred._step_measurement_type.name == mode, f"Unexpected measurement for {q} {b}")
        if not q:
            require(math.isclose(stage._owner_cpu_overhead_ms(), owners[b], abs_tol=1e-8)
                    and stage.forward_launch_stall_time(0.)==0., f"Unexpected FULL CPU charge b={b}")
        size = (q+b if q else sources.padded(b))*sources.BYTES
        expected = backend._lookup(backend._curves, cc.KEY if q else sources.KEY, size)
        for value in (first.attention_all_reduce_time, first.mlp_all_reduce_time):
            require(math.isclose(value, expected, abs_tol=1e-10),
                    f"Wrong TP pricing for {q} {b}: {value} vs {expected}")


def build(source, work, *, details=None):
    """Initialize once in the parent process and inherit through fork.

    work should be a dedicated directory, independent of the training evidence.
    No validation traces are opened during training. After initialization all
    predictions are CPU-only calls to the live native predictor.
    """
    source, work = Path(source).resolve(), Path(work).resolve()
    raw = ROOT/"graph_raw"
    require(not any(work.is_relative_to(path) for path in [source, ROOT]),
            "Keep fit outputs outside of the input directories")
    require(raw == (ROOT/"graph_raw").resolve(), "Graph evidence must belong to the A100 job")
    require(not (work/"cache").exists() and not (work/"cpu").exists(), "Use a fresh fit directory")
    source_checksum = sources.verify_frontier(source)
    work.mkdir(parents=True, exist_ok=True)
    saved = (Path.cwd(), sys.argv, sys.path[:])
    info = dict(frontier_revision=cc.REVISION, frontier_python_sha256=source_checksum,
                decode_cuda_graph_mode="full_decode_only",
                cudagraph_capture_sizes=CAPTURE, native_graph_sha256=sources.sha(Path(__file__)),
                profile_adapter_sha256=sources.sha(Path(sources.__file__)))
    env = dict(VIDUR_DISABLE_WANDB="1", WANDB_DISABLED="true", WANDB_MODE="disabled",
               CUDA_VISIBLE_DEVICES="", XDG_CACHE_HOME=str(work/"xdg"), MPLCONFIGDIR=str(work/"mpl"),
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               NUMEXPR_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    try:
        with patch.dict(os.environ, env):
            sys.path.insert(0, str(source))
            os.chdir(work)
            import native_attention
            require(Path(native_attention.__file__).resolve().parent == Path(__file__).resolve().parent,
                    "Unexpected attention adapter")
            evidence = sources.graph_cpu()
            pred = _fit(source, ROOT/"cpu"/CPU, evidence, info)
            pred._cc_backend = sources.measured_backend(pred, raw/"custom_tp", info)
            pred = native_attention.apply(pred, source, work, details=info)
            info["native_attention_sha256"] = sources.sha(Path(native_attention.__file__))
            _policy(pred)
            _check_dispatch(pred, ROOT/"cpu"/CPU)
            info["attention_stage_checks"] = native_attention.check_runtime(pred, stage_for)
            sources.dump(work/"native_fit.json", info)
            if details is not None:
                details.update(info)
            return pred
    finally:
        os.chdir(saved[0])
        sys.argv = saved[1]
        # Keep the selected Frontier available for lazy operator imports.
        sys.path[:] = ([str(source)] if str(source) not in saved[2] else []) + saved[2]

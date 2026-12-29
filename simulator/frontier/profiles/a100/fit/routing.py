"""Route A100 pure FULL Decode using complete, observed 94-layer expert histograms.

The adapter supplies only MoE inputs. It never reads latency observations,
changes a regressor or assigns a time. Other batch types use the original
Frontier materializer and unmodified routing ratios.
"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
from statistics import mean,median

from a100 import ROOT, ENGINE, check_device
CAPTURE=(1,2,4,8,16,24,32)
CHECK=(15,17)
LAYERS=94
EXPERTS=128
TOPK=8


def require(test,msg):
    if not test:
        raise ValueError(msg)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(folder=None):
    from collections import defaultdict
    folder=Path(folder or ROOT/"graph_raw/routing").resolve()
    path=folder/"hist.jsonl"
    manifest=json.loads((folder/"manifest.json").read_bytes())
    require(folder==(ROOT/"graph_raw/routing").resolve(), "Use the current A100 job's full decode histogram")
    check_device(manifest["device_name"],manifest["device_capability"])
    args=manifest["engine_args"]
    cc=args["compilation_config"]
    require(manifest["vllm"]=="0.10.2" and manifest["synthetic"] is True and
            manifest["seed"]==817095 and manifest["hook"]=="FusedMoE.select_experts" and
            manifest["token_lengths"]==[112,192,256] and manifest["hist_sha256"]==sha(path) and
            manifest["collector_sha256"]==ENGINE["collectors"]["route_probe.py"] and
            Counter(manifest["widths"])==Counter({b:LAYERS for b in CAPTURE}),"Routing provenance")
    require(args["tensor_parallel_size"]==8 and args["pipeline_parallel_size"]==1 and
            args["dtype"]=="bfloat16" and args["max_num_seqs"]==32 and not args["enable_expert_parallel"]
            and args["enforce_eager"] is False and cc["cudagraph_mode"]=="FULL_DECODE_ONLY" and
            list(CAPTURE)==cc["cudagraph_capture_sizes"],"Routing configuration mismatch")
    training=ENGINE
    require(training["device_name"]==manifest["device_name"] and training["config_sha256"]==manifest["config_sha256"]
            and training["runtime_versions"]["torch"]==manifest["torch"]
            and training["engine_args"]==args,"Expert routing and measured decode use different engines")
    rows=defaultdict(dict)
    for line in path.read_text().splitlines():
        r=json.loads(line)
        b,pad=r["batch"],r["padded"]
        require(b in CAPTURE+CHECK and pad==next(n for n in CAPTURE if b<=n),"Capture width mismatch")
        key=r["rep"],r["step"]
        require(key not in rows[b],"Duplicate route")
        counts=r["counts"]
        require(len(counts)==LAYERS and all(len(row)==EXPERTS and sum(row)==pad*TOPK and
              all(type(v) is int and 0<=v<=pad for v in row) for row in counts),"Invalid expert counts")
        rows[b][key]=counts
    expected={(rep,step) for rep in range(3) for step in range(6)}
    require(set(rows)==set(CAPTURE+CHECK) and all(set(group)==expected for group in rows.values()),
            "Need all train and reserved histograms")
    return manifest,rows


def medoid(group):
    """Minimize total L1 distance across all 94 layers. Keep the original expert IDs.

    Each layer contributes the number of active experts and its ordered
    load distribution. Sorting for distance ignores arbitrary permutations
    of expert IDs, which do not alter Frontier's EP1 grouped GEMM features.
    """
    import numpy as np
    keys=sorted(group)
    values=np.array([group[k] for k in keys],dtype=np.int32)
    active=(values>0).sum(axis=-1)
    features=np.concatenate([active[:,:,None],np.sort(values,axis=-1)],axis=2).astype(np.int32)
    dist=[int(np.abs(x-features).sum()) for x in features]
    idx=min(range(len(keys)),key=lambda i:(dist[i],keys[i]))
    chosen=keys[idx]
    stats=dict(rep=chosen[0],step=chosen[1],n=len(keys),total_l1=dist[idx],
               mean_active=float(active[idx].mean()),min_active=int(active[idx].min()),
               max_active=int(active[idx].max()),all_steps_mean_active=float(active.mean()),
               all_steps_median_active=float(np.median(active.mean(axis=1))),
               histogram_sha256=hashlib.sha256(values[idx].astype("<i4").tobytes()).hexdigest())
    return tuple(tuple(row) for row in group[chosen]),stats


def select(groups):
    """Selection uses only unpadded capture widths. B15/17 never participate."""
    templates={}
    selections={}
    for b in CAPTURE:
        templates[b],selections[str(b)]=medoid(groups[b])
    return templates,selections


class _Workloads:
    def __init__(self,templates):
        from frontier.moe_ep_workload import build_contiguous_expert_ownership
        self.templates=templates
        self.ownership=build_contiguous_expert_ownership(EXPERTS,1)
        # Check all 658 integer conversions before exposing this instance.
        for b in CAPTURE:
            for layer in range(LAYERS):
                self.materialize(0,layer,b)

    @lru_cache(maxsize=1316)
    def materialize(self,replica,layer,b):
        from frontier.moe_ep_workload import materialize_layer_ep_workload
        counts=self.templates[b][layer]
        native=materialize_layer_ep_workload(
            # Pass integer weights. Frontier normalizes once inside its own
            # ratio validator. Pre-dividing would compound FP roundoff at B24.
            routing_ratios=dict(enumerate(counts)),
            target_replica_id=replica,global_layer_id=layer,routing_token_count=b,
            router_topk=TOPK,total_expert_num=EXPERTS,moe_expert_parallel_size=1,
            expert_to_ep=self.ownership,policy_id="balanced")
        require(tuple(native.global_per_expert_tokens[i] for i in range(EXPERTS))==counts and
                native.total_routed_assignments==b*TOPK,"Integer routing conservation failed")
        return native


# Keep the legacy private attribute names used by the scalar replay adapter.
class _HistogramInput:
    """Descriptor-based dispatch stays bound to a shallow copy of the predictor."""
    __slots__=()

    def _materialize_layer_ep_workload(self,batch,cluster_type,layer_id,routing_source=None):
        if (batch.num_prefill_tokens or not batch.num_decode_tokens or
                self._get_decode_cuda_graph_runtime_mode(batch)!="FULL"):
            return self._h20_base_materialize(batch,cluster_type,layer_id,routing_source)
        width=int(batch.get_effective_total_tokens_for_compute(cluster_type))
        require(routing_source is None and cluster_type==self._cluster_type and
                width==next(n for n in CAPTURE if batch.num_decode_tokens<=n),
                "Unexpected FULL decode materialization")
        return self._h20_routing.materialize(int(batch.replica_id),int(layer_id),width)


@lru_cache(None)
def _routed_type(base):
    return type("A100MeasuredDecode"+base.__name__,(base,),{
        "__slots__":(),
        "_h20_base_materialize":base._materialize_layer_ep_workload,
        "_materialize_layer_ep_workload":_HistogramInput._materialize_layer_ep_workload})


def _attach(pred,templates):
    cfg=pred._replica_config
    require(pred._model_config.num_layers==LAYERS and cfg.total_expert_num==EXPERTS and
            cfg.router_topk==TOPK and cfg.moe_tensor_parallel_size==8 and cfg.moe_expert_parallel_size==1
            and cfg.num_pipeline_stages==1 and not cfg.moe_skip_padding and
            pred._moe_routing_distribution_type=="balanced" and pred._cluster_type.name=="MONOLITHIC"
            and "_materialize_layer_ep_workload" not in vars(pred) and
            "_h20_routing" not in vars(pred),"Need a fresh native balanced A100 TP8 EP1 predictor")
    adapter=_Workloads(templates)
    # Only this predictor instance is extended. The upstream files, global
    # dispatch, balanced caches, launch accounting and timing models stay intact.
    pred.__class__=_routed_type(type(pred))
    pred._h20_routing=adapter
    return pred


def apply(pred,*,raw=None,details=None):
    manifest,groups=load(raw)
    templates,selections=select(groups)
    _attach(pred,templates)
    record=dict(device_name=manifest["device_name"],adapter_sha256=sha(Path(__file__)),hist_sha256=manifest["hist_sha256"],collector_sha256=manifest["collector_sha256"],
                config_sha256=manifest["config_sha256"],
                method="One empirical medoid per padded width, sum L1 of sorted counts and active experts per layer",
                training_widths=CAPTURE,reserved_widths=CHECK,training_steps=126,reserved_steps=36,
                selection=selections,scope="FULL decode only, original EP1 materialization using observed ratios",
                calibration="No timings used. No fitted prices changed.")
    pred._a100_routing_details=record
    if details is not None:
        details["a100_routing"]=record
    return pred


def verify(pred,stage_for):
    """Verify full-layer accounting and clone binding without using measured times."""
    from copy import copy
    from frontier.moe_load_imbalance import block_size_m_for_tokens
    from frontier.operator_work.grouped_gemm import grouped_gemm_lane_work
    import pandas as pd
    import numpy as np
    adapter=pred._h20_routing
    gemm=pred._models_kernel_only["moe_grouped_gemm"]
    columns=gemm._frontier_feature_names
    ranges=gemm._frontier_block_size_m_ranges
    require(tuple(columns)==("domain_routed_rows","local_padded_rows","active_local_experts")
            and ranges[0][0]==1 and ranges[-1][1]>=8192,"Incomplete grouped GEMM profile")
    features={}
    for b in CAPTURE:
        keys=[]
        block=block_size_m_for_tokens(ranges,b)
        for counts in adapter.templates[b]:
            w=grouped_gemm_lane_work(domain_routed_rows=sum(counts),local_token_counts=counts,block_size_m=block)
            keys.append(tuple(getattr(w,name) for name in columns))
        features[b]=keys
    unique=sorted(set(k for keys in features.values() for k in keys))
    missing=[k for k in unique if k not in gemm._frontier_exact_lookup]
    prices={k:gemm._frontier_exact_lookup[k] for k in unique if k in gemm._frontier_exact_lookup}
    if missing:
        inferred=gemm.predict(pd.DataFrame(missing,columns=columns))
        require(np.all(np.isfinite(inferred)&(inferred>0)),"Invalid native MoE model results")
        prices.update(zip(missing,map(float,inferred),strict=True))
    clone=copy(pred)
    clone._operator_costs=copy(pred._operator_costs)
    clone._operator_costs._record_kernel_count=clone._record_kernel_count
    require(clone._materialize_layer_ep_workload.__self__ is clone,"Shallow copy binding")
    checks=[]
    for b in CAPTURE+CHECK:
        p=next(n for n in CAPTURE if b<=n)
        stage=stage_for(pred,0,0,[1036]*b,full_stage=True)
        twin=stage_for(clone,0,0,[1036]*b,full_stage=True)
        require(math.isclose(stage.model_time_ms,twin.model_time_ms,abs_tol=1e-10),
                "Clone changed native computation")
        times=[layer.moe_or_mlp_time_component.moe_grouped_gemm_time for layer in stage.layer_execution_times]
        deviation=max(abs(t-prices[key]) for t,key in zip(times,features[p],strict=True))
        require(len(times)==94 and deviation<1e-9,"Per-layer GEMM costs do not match supplied counts")
        checks.append(dict(batch=b,padded=p,block_size_m=block_size_m_for_tokens(ranges,p),
                           layers=len(times),grouped_gemm_ms=sum(times),
                           exact_layers=sum(k in gemm._frontier_exact_lookup for k in features[p]),
                           max_error_ms=deviation,active_experts=mean(k[2] for k in features[p])))
    return checks

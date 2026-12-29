"""Attach two refitted native Frontier attention models to a freshly built predictor.

Each input is independently admitted by Frontier. The local code joins the
four raw dataframes in memory and registers the resulting native estimators.
It creates no replacement profiling artifact, lookup grid or interpolation.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from pathlib import Path

from a100 import ROOT, ENGINE, check_device
MODEL = "Qwen3-235B-A22B"


def require(test,description):
    if not test:
        raise ValueError(description)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def admission(root,kind,planner):
    """Read native CSV bytes after checking the release, sweep, SKU and reduction."""
    import pandas as pd
    from frontier.provenance import AdmissionPolicy, read_admitted_bytes
    from frontier.provenance.uniformity import normalize_sku_token
    info = json.loads((root/"attention.json").read_bytes())
    file = root/"compute/a100"/MODEL/"attention_kernel_only.csv"
    raw, receipt = read_admitted_bytes(
        file,policy=AdmissionPolicy.strict(expected_vllm_version="v0.10.2"),producer_family="attention")
    require(receipt.route=="staged_generation" and receipt.verification_status=="verified"
            and normalize_sku_token(receipt.device_sku)=="a100" and receipt.platform=="cuda"
            and raw==file.read_bytes() and receipt.manifest_sha256==info["manifest_sha256"],
            f"Unverified Frontier generation: {file}")
    require(bool(receipt.device_names), "Missing A100 device names")
    for device in receipt.device_names:
        check_device(device)
    require(info["kind"]==kind and info["source_sha256"]==sha(file) and root/info["source"]==file
            and info["map_sha256"]==sha(root/"attention.csv") and info["sweep_sha256"]==sha(root/"sweep.json"),
            f"Generation or reduction mismatch: {file}")
    plan = json.loads((root/"sweep.json").read_bytes())["rows"]
    rows = pd.read_csv(io.BytesIO(raw),low_memory=False)
    spec = dict(n_embd=4096,n_q_head=64,n_kv_head=4,num_tensor_parallel_workers=8,block_size=16,
                max_model_len=163840,measurement_type="KERNEL_ONLY",attention_backend="FLASHINFER",
                profiling_precision="BF16",quant_signature="none")
    require(all(rows[col].eq(value).all() for col,value in spec.items()),f"Wrong A100 TP8 profile {file}")
    originals={r["sweep_row_id"]:r for r in csv.DictReader(raw.decode().splitlines())}
    require(len(plan)==len(rows)==len(originals)==info["samples"],"Sweep count mismatch")
    for shape in plan:
        r=originals[shape["sweep_row_id"]]
        require(all(json.loads(r[k])==v for k,v in shape.items() if k!="sweep_row_id"),"Layout mismatch")
        for name,widths in (("prefill","prefill_seq_lens"),("decode","decode_kv_cache_sizes")):
            if shape[widths]:
                prefix=f"time_stats.attn_{name}."
                require(float(r[prefix+"count"])>=5 and 0<float(r[prefix+"median"])<math.inf
                        and 0<float(r[prefix+"kernel_count"])<math.inf,"Bad kernel timing")
    info.update(device_names=list(receipt.device_names), device_sku=receipt.device_sku,
                planner_sha256=ENGINE["collectors"][planner+".py"], runtime_versions=dict(receipt.runtime_versions))
    return info,rows


def _install(pred, additions, details):
    import pandas as pd
    from frontier.types import MeasurementType
    from frontier.execution_time_predictor.prediction_family_trainers import dense_attention_kernel_fits
    from frontier.execution_time_predictor.per_unit_times import PerUnitTimeRegressor
    from sklearn.ensemble import RandomForestRegressor

    family = MeasurementType.KERNEL_ONLY
    require("_dense_attention_kernel_time" not in vars(pred),"Expected an unmodified native attention method")
    with pred._temporary_measurement_type(family):
        base_path=Path(pred._attention_input_file)
        base=pred._load_attention_df(pred._attention_input_file)
        require(base["is_true_mixed_batch"].eq(True).any(),"The existing measured mixed training rows are required")
        combined=pd.concat([base,*additions],ignore_index=True,sort=False)
        training=pred._get_attention_df_with_derived_features(combined)
        require(len(training)==len(base)+sum(map(len,additions)),"Training inputs changed")
        names={pred._dense_attention_prefill_op_name(),pred._dense_attention_decode_op_name()}
        models={}
        about={}
        for fit in dense_attention_kernel_fits(training,family):
            name=fit["model_name"]
            require(name in names and name not in models,"Unexpected training target")
            original=pred._models_kernel_only[name]
            # No synthetic file is supplied. Native model identity includes every
            # training row, its target, the feature order and the original run scope.
            model=pred._train_model(**fit)
            count=model._frontier_kernel_count_model
            require(isinstance(model,PerUnitTimeRegressor) and isinstance(model.ratio,RandomForestRegressor)
                    and isinstance(count,RandomForestRegressor) and
                    set(model._frontier_exact_lookup)==set(count._frontier_exact_lookup),
                    f"Expected native times and launch counts: {name}")
            supplied = fit["df"]["sweep_row_id"].notna().any()
            if supplied:
                require(model._frontier_model_hash!=original._frontier_model_hash and
                        count._frontier_model_hash!=original._frontier_kernel_count_model._frontier_model_hash,
                        f"Reused original model identity for {name}")
            models[name]=model
            about[name]=dict(rows=len(fit["df"]),features=fit["feature_cols"],target=fit["target_col"],
                estimator=type(model).__name__,second_stage=type(model.ratio).__name__,
                trees=model.ratio.n_estimators,depth=model.ratio.max_depth,
                model_hash=model._frontier_model_hash,exact_profiles=len(model._frontier_exact_lookup),
                kernel_count_hash=count._frontier_model_hash,previous_hash=original._frontier_model_hash,
                previous_kernel_count_hash=original._frontier_kernel_count_model._frontier_model_hash)
        require(set(models)==names,"Expected both attention operators")
        costs=pred._operator_costs
        before=dict(costs._tables[family])
        pred._models_kernel_only.update(models)
        records=pred._predict_for_attention_layer_models()
        require(names<=records.keys(),"Missing native runtime model")
        current={**before,**{name:records[name] for name in names}}
        costs.set_family(family,pred._models_kernel_only,current)
        for name,model in models.items():
            costs._cached_answers(name).clear()
            costs._cached_answers(name+"_kernel_count").clear()
            require(costs._predictions[name]["_model"] is model and costs._models[name] is model
                    and costs._predictions[name]["_exact_lookup"] is model._frontier_exact_lookup,
                    "Operator registration failed")
        require(all(costs._predictions[k] is v for k,v in before.items() if k not in names),
                "A non-attention operator changed")
        details.update(original_rows=len(base),original_sha256=sha(base_path),
                       original_mixed_rows=int(training.is_true_mixed_batch.sum()),total_rows=len(training),
                       models=about)
    return pred


def check_runtime(pred,stage_for=None):
    """Check A,B,A context changes against raw RF and native exact feature records.

    If stage_for is supplied, verify attention charged in the native 94-layer
    stage on real graph or eager execution metadata for each probe.
    """
    from frontier.types import MeasurementType
    from frontier.operator_work.attention import attention_work
    import pandas as pd
    results=[]
    with pred._temporary_measurement_type(MeasurementType.KERNEL_ONLY):
        for q,c,contexts in ((8192,24576,()),(7787,76219,()),(7787,133999,()),(7787,76219,()),
                             (0,0,(2048,)*8),(0,0,(8283,)*8),(0,0,(120499,)*8),(0,0,(8283,)*8),
                             (4096,24576,(1024,)*8),(3197,90117,(13721,)*8),
                             (0,0,(8192,)*8),(0,0,(65529,)+(1,)*7)):
            work=attention_work(prefill_query_tokens=[q] if q else [],prefill_cached_tokens=[c] if q else [],
                                decode_context_tokens=contexts)
            layers=None
            if stage_for is not None:
                layers=stage_for(pred,q,c,contexts,full_stage=True).layer_execution_times
                require(len(layers)==94,"Expected a complete stage")
            for present,name,component in (
                (q,pred._dense_attention_prefill_op_name(),"attention_prefill_execution_time"),
                (contexts,pred._dense_attention_decode_op_name(),"attention_decode_execution_time")):
                if not present:
                    continue
                model=pred._models_kernel_only[name]
                key=tuple(getattr(work,f) for f in model._frontier_feature_names)
                exact=key in model._frontier_exact_lookup
                if exact:
                    expected=model._frontier_exact_lookup[key]
                else:
                    expected=float(model.predict(pd.DataFrame([key],columns=model._frontier_feature_names))[0])
                value=pred._dense_attention_kernel_time(name,work)
                require(0<value<math.inf and math.isclose(value,expected,rel_tol=1e-9,abs_tol=1e-10),
                        f"Prediction cache returned a stale value for {name} {key}")
                counts=model._frontier_kernel_count_model
                recovered=pred._operator_costs.kernel_count(name,counts,key,model._frontier_feature_names)
                if exact:
                    expected_count=counts._frontier_exact_lookup[key]
                else:
                    expected_count=float(counts.predict(pd.DataFrame([key],columns=model._frontier_feature_names))[0])
                require(0<recovered<math.inf and math.isclose(recovered,expected_count,abs_tol=1e-10),
                        f"Kernel count cache returned a stale value for {name} {key}")
                if layers is not None:
                    require(all(math.isclose(getattr(layer,component),expected,rel_tol=1e-9,abs_tol=1e-10)
                                for layer in layers),
                            f"Stage did not charge {name} for {key}")
                results.append(dict(operator=name,q=q,c=c,b=len(contexts),total=sum(contexts),
                                    longest=max(contexts,default=0),exact=exact,
                                    expected_kernels=float(expected_count),actual_kernels=recovered,
                                    expected_ms=expected,actual_ms=value,stage_checked=layers is not None))
    for name in (pred._dense_attention_prefill_op_name(),pred._dense_attention_decode_op_name()):
        cases=[r for r in results if r["operator"]==name]
        require({r["exact"] for r in cases}=={True,False},"Need measured and regressed probes")
        a,b,again=cases[1:4]
        require(a==again and b["actual_ms"]>a["actual_ms"],"History dependence or repeatability failed")
    return results


def apply(pred,source,work,*,details=None,data_root=None,include_skew=True):
    """Refit both KERNEL_ONLY attention operators before running any prediction.

    source is the pinned Frontier checkout. work is the active fit directory
    supplied by the caller. The predictor owns its normal estimator cache.
    data_root defaults to the experiment JOB containing long_* and skew.
    """
    from frontier import config
    source=Path(source).resolve()
    require(Path(config.__file__).resolve().is_relative_to(source),"Unexpected Frontier import")
    root=Path(data_root).resolve() if data_root else ROOT
    prefill,decode,skew="long_attn","long_decode","skew"
    pmeta,p=admission(root/"long_attn","prefill",prefill)
    dmeta,d=admission(root/"long_decode","decode",decode)
    record=dict(prefill=pmeta,decode=dmeta,
        method="Independently admitted rows joined in memory. Native dense_attention_kernel_fits, "
               "_train_model, _predict_for_attention_layer_models, set_family. "
               "No profiling publication modified. No simulator grid or local interpolation.",
        calibrated_targets=["attn_prefill","attn_decode"],runtime="native exact measured features or fitted RF")
    additions=[p,d]
    if include_skew:
        smeta,s=admission(root/"skew","skew",skew)
        require((s.longest_decode_context_tokens*s.decode_requests>s.decode_context_tokens).all(),
                "Uniform contexts in the unequal-history training set")
        additions.append(s)
        record["skew"]=smeta
    if details is not None and "profile_inputs" in details:
        base=details["profile_inputs"]["atten_kernel_only"]
        for key in ("prefill","decode","skew") if include_skew else ("prefill","decode"):
            m=record[key]
            require(set(m["device_names"]) == set(base["device_names"]) and
                    all(m["runtime_versions"][k] == base["runtime_versions"][k]
                        for k in ("vllm","torch","torch_cuda","triton","flashinfer")),
                    f"Different GPU or runtime for attention {key}")
    _install(pred,additions,record)
    features=record["models"][pred._dense_attention_decode_op_name()]["features"]
    require(("longest_decode_context_tokens" in features)==include_skew,"Unexpected history features")
    record["runtime_checks"]=check_runtime(pred)
    if include_skew:
        uniform,unequal=record["runtime_checks"][-2:]
        require(uniform["exact"] and unequal["exact"] and uniform["total"]==unequal["total"]
                and uniform["longest"]!=unequal["longest"],"Same total, different maximum test")
    if details is not None:
        details["native_attention"]=record
    print("Frontier native attention ready",record["total_rows"],record["models"],flush=True)
    return pred

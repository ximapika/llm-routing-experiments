"""Verify, unpack or train the portable A100 TP8 Frontier profile on CPU."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tarfile

HERE = Path(__file__).resolve().parent
GPU_KV_TOKENS = 322816
ARCHIVE = HERE/"training.tar.xz"
EVIDENCE = "9b7c81429de27c1b40e7b97b3273150fe2a41a80cd183e5c572aa2769f1edbd2"
PROBES = [(8192,65536,()), (57,128,(5500,781)), (0,0,(14650,)*32), (0,0,(1234,))]


def require(ok, label):
    if not ok:
        raise ValueError(label)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def unpack(dest=None):
    """Verify all archive members and recreate public CSV names from the admitted generations."""
    for line in (HERE/"SHA256SUMS").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        require(sha((HERE/name).read_bytes())==digest, f"Checksum mismatch for {name}")
    evidence = (HERE/"reference.json").read_bytes()
    require(sha(evidence)==EVIDENCE, "Wrong A100 reference")
    ref = json.loads(evidence)
    require(ref["gpu_kv_tokens"] == GPU_KV_TOKENS, "A100 KV capacity mismatch")
    entries = json.loads((HERE/"index.json").read_bytes())["files"]
    expected = set(ref["profiles"].values()) | set(ref["attention"]) | set(ref["tp"]) | {ref["routing"]}
    require(expected <= set(entries.values()), "Missing measured input")
    if dest:
        dest.mkdir(parents=True,exist_ok=False)
    seen = set()
    pointers = {}
    with tarfile.open(ARCHIVE,"r|xz") as archive:
        for obj in archive:
            n = obj.name
            require(n in entries and n not in seen and obj.isfile() and not Path(n).is_absolute()
                    and ".." not in Path(n).parts, f"Invalid member {n}")
            data = archive.extractfile(obj).read()
            require(sha(data)==entries[n], f"Corrupt member {n}")
            seen.add(n)
            if Path(n).name.startswith("current."):
                pointers[Path(n)] = json.loads(data)
            if dest:
                path = dest/n
                path.parent.mkdir(parents=True,exist_ok=True)
                with path.open("xb") as f:
                    f.write(data)
    require(seen==set(entries) and len(pointers)==12, "Incomplete training package")
    for ptr, header in pointers.items():
        mf = ptr.parent/header["manifest_relpath"]
        require(entries[str(mf)]==header["manifest_sha256"], "Invalid generation pointer")
        if dest:
            pub = json.loads((dest/mf).read_bytes())
            for name, desc in pub["expected_files"].items():
                if not desc["present"]:
                    continue
                staged = mf.parent/desc["staged_relpath"]
                require(entries[str(staged)]==desc["sha256"], f"Wrong generation artifact {staged}")
                if name.endswith(".csv"):
                    require(Path(name).name==name, "Invalid published name")
                    target = dest/ptr.parent/name
                    try:
                        os.link(dest/staged,target)
                    except OSError:
                        with target.open("xb") as f:
                            f.write((dest/staged).read_bytes())
    print(f"Verified {len(entries)} files and {len(pointers)} Frontier publications.",flush=True)
    return ref


def build(source, work):
    """Return an initialized, routed native predictor in this process. Use a fresh work directory."""
    source, work = Path(source).resolve(), Path(work).resolve()
    require((source/"frontier/simulator.py").is_file(), "Pass the pinned Frontier checkout via --source")
    require(not work.is_relative_to(HERE) and not work.is_relative_to(source), "Keep training output outside the sources")
    ref = unpack(work/"inputs")
    os.environ.update(FRONTIER_A100_INPUTS=str(work/"inputs"), CUDA_VISIBLE_DEVICES="",
                      OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      NUMEXPR_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    sys.path.insert(0,str(HERE/"fit"))
    import native_graph as ng
    import routing
    require(ng.ROOT==work/"inputs" and all(Path(m.__file__).resolve().parent==HERE/"fit"
            for m in (ng,ng.sources,routing)), "Use a fresh process for this profile")
    info = {}
    pred = ng.build(source,work/"fit",details=info)
    routing.apply(pred, details=info)
    info["routed_checks"] = routing.verify(pred,ng.stage_for)
    require(info["device_name"]==ref["device_name"] and
            {k:v["sha256"] for k,v in info["profile_inputs"].items()}==ref["profiles"]
            and [info["native_attention"][k]["map_sha256"] for k in ("prefill","decode","skew")]==ref["attention"]
            and [info[x]["tp_json_sha256"] for x in ("eager_tp","graph_tp")]==ref["tp"]
            and info["a100_routing"]["hist_sha256"]==ref["routing"], "Different measured basis")
    prices = [ng.predict(pred,q,c,x,False,full_stage=True) for q,c,x in PROBES]
    delta = max(abs(x-y) for a,b in zip(prices,ref["first_predictions"],strict=True)
                for x,y in zip(a,b,strict=True))
    require(math.isfinite(delta) and delta<1e-8, f"Archived probe mismatch {delta} ms")
    info.update(reference_sha256=EVIDENCE, first_predictions=prices, max_probe_error_ms=delta)
    ng.sources.dump(work/"fit/native_fit.json",info)
    print(f"Verified full-stage A100 probes, maximum difference {delta:.3g} ms",flush=True)
    return pred


def make_timing(work, source=HERE.parents[3]/"third_party/Frontier"):
    """Fit once and expose the 94-layer predictor to the routing simulator."""
    from dataclasses import replace
    from functools import partial
    from simulator.frontier.native import NativeTiming

    predictor = build(source, work)
    import native_graph
    predict = partial(native_graph.predict, predictor, full_stage=True)
    timing = NativeTiming.from_frontier(predictor, gpu="A100", predict=predict)
    return replace(timing, reference_sha256=EVIDENCE)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=HERE.parents[3]/"third_party/Frontier")
    parser.add_argument("--work",type=Path)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--verify",action="store_true")
    mode.add_argument("--unpack",type=Path)
    opts=parser.parse_args()
    if opts.verify or opts.unpack:
        unpack(opts.unpack)
    elif opts.work:
        build(opts.source,opts.work)
    else:
        parser.error("Choose --verify, --unpack DIR, or --work DIR")

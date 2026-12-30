#!/usr/bin/env bash
# Invoked by the supervisor after it verifies the DLC generation and role.
set -euo pipefail
umask 077
cd "${D:?}"
exec python3 -B - <<'PY'
import fcntl
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import re
import subprocess as sp
import time


def require(ok, reason):
    if not ok:
        raise SystemExit(reason)


# Keep the cross-node rank out of vLLM's local distributed environment.
mode, name, old, master, rank, role = (os.environ.pop(k) for k in
                                      ("MODE", "JOB", "PREV", "MASTER", "RANK", "ROLE"))
require(re.fullmatch("w15x[0-9a-f]{12}", name) and name != old, "Invalid generation")
require(re.fullmatch("w15(b|x[0-9a-f]{12})", old), "Invalid previous generation")
require(rank in map(str, range(12)) and role == ("master-0" if rank == "0"
        else f"worker-{int(rank)-1}"), "Invalid node role")
network = ipaddress.IPv4Network(os.environ.pop("W1_VPC_CIDR"))
reserved = (network.network_address, network.broadcast_address)
master_ip = ipaddress.IPv4Address(master)
require(master_ip in network and master_ip not in reserved, "Invalid controller address")
jobs, results = Path("jobs"), Path("results15")
job, prev = jobs/name, jobs/old
source = Path("src15/true-machine")
ref = Path("../llm-routing-a100-20261228")
python = ref/"venv/bin/python"
data = ref/"single-window-20261229/kv1"
reference = Path("outputs/a100-w1-kv80-15min-20261229-samples/result.json.gz")
baseline = (jobs/"w15a/plan.json").read_bytes()
require(hashlib.sha256(baseline).hexdigest() == os.environ.pop("W1_PLAN_SHA256"),
        "Unexpected NAS plan")
require(prev.is_dir() and results.is_dir() and not job.is_symlink(), "Wrong NAS root")
for stop in (Path("STOP"), jobs/"STOP", jobs/"w15-STOP", prev/"pause", prev/"finish",
             prev/"STOP", job/"pause", job/"finish", job/"STOP", job/"stop"):
    require(not stop.exists(), f"Operator hold or stopped job: {stop}")
os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")


def idle():
    attrs = "uuid,name,memory.total,memory.used,utilization.gpu"
    raw = sp.check_output(["nvidia-smi", "--query-gpu="+attrs, "--format=csv,noheader,nounits"],
                          text=True, timeout=10)
    seen = set()
    for row in raw.splitlines():
        uuid, model, total, used, load = map(str.strip, row.split(","))
        require(model == "NVIDIA A100-SXM4-80GB" and int(total) == 81920 and
                int(used) <= 1024 and int(load) <= 5 and uuid not in seen, f"GPU not ready: {uuid}")
        seen.add(uuid)
    require(len(seen) == 8, "Need eight GPUs")
    apps = sp.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                           text=True, timeout=10)
    require(not apps.strip(), "Active GPU process")
    processes = sp.check_output(["ps", "-eo", "args="], text=True)
    require(not re.search(r"/(?:true|real)-machine/(?:w1_node\.sh|w1_controller\.py|worker\.py|"
                          r"w1_cache_audit\.py|w1_report\.py|w1_health\.py|warm_weights\.py)\s",
                          processes), "Active W1 process")


def launch(key, cmd, log=None, pass_fds=()):
    # Do not keep the SSH streams open. The controller alone inherits the NAS lock.
    with (job/(log or key+".boot")).open("xb") as stream:
        child = sp.Popen(cmd, stdin=sp.DEVNULL, stdout=stream, stderr=sp.STDOUT,
                         start_new_session=True, pass_fds=pass_fds)
    (job/(key+".pid")).write_text(str(child.pid)+"\n")
    return child


def running(key, marker):
    pid = int((job/(key+".pid")).read_text())
    args = sp.check_output(["ps", "-p", str(pid), "-o", "args="], text=True)
    require(marker in args and name in args and not (job/(key+".status")).exists(),
            f"{key} is not active in {name}")


def endpoint():
    require((job/"plan.json").read_bytes() == baseline, "New plan differs from w15a")
    require(json.loads((job/"endpoint.json").read_text())["host"] == master, "Wrong master")


def prepare():
    require(rank == "0", "Only the master prepares the controller")
    if (job/"ready").exists():
        endpoint()
        running("control", "w1_node.sh")
        running("audit", "w1_cache_audit.py")
        running("report", "w1_report.py")
        return "OK"
    # Equivalent to flock -n. Never unlink the file or explicitly unlock the
    # shared open file description. The last controller process closes it.
    lock = (jobs/"w15-controller.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    plan = json.loads(baseline)
    pending = []
    for index, label in enumerate(plan["order"]):
        result = results/label/"w0.json"
        if not result.is_file():
            pending.append(label)
            continue
        doc = json.loads(result.read_bytes())
        require(doc["epoch"] == index and doc["window"] == 0 and
                all(doc[k] == plan[k] for k in ("sample", "seed", "mask", "package", "config")) and
                doc["stats"]["finished"] == len(doc["jobs"]) == plan["cohort"][0] and
                doc["stats"]["outputs"] == plan["cohort"][-1], f"Invalid result for {label}")
    if not pending:
        return "COMPLETE"
    idle()
    job.mkdir(mode=0o700)
    for label in pending:
        folder = results/label
        if not (folder/"w0.started").is_file():
            continue
        archive = prev/"interrupted"/label
        archive.parent.mkdir(mode=0o700, exist_ok=True)
        require(not archive.exists() and not folder.is_symlink() and
                not (folder/"w0.json").exists(), f"Unsafe archive for {label}")
        if (results/"progress.json").exists():
            with (folder/"last-progress.json").open("xb") as out:
                out.write((results/"progress.json").read_bytes())
        folder.rename(archive)
    ctl = launch("control", ["bash", source/"w1_node.sh", name, "control", "--host", master],
                 pass_fds=(lock.fileno(),))
    for _ in range(90):
        require(ctl.poll() is None, "Controller exited during initialization")
        if (job/"endpoint.json").exists():
            break
        time.sleep(1)
    endpoint()
    audit = launch("audit", [python, "-B", source/"w1_cache_audit.py", data, results,
                              "--watch-job", job], "audit.log")
    report = launch("report", [python, "-B", source/"w1_report.py", results, "--reference",
                                reference, "--watch-job", job], "report.log")
    time.sleep(1)
    require(all(p.poll() is None for p in (ctl, audit, report)), "Controller or watcher exited")
    (job/"ready").touch(exist_ok=False)
    return "OK"


def start():
    require((job/"ready").is_file(), "Controller is not ready")
    endpoint()
    lock = (job/f"start-{rank}.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (job/f"{rank}.pid").is_file():
        running(rank, "w1_node.sh")
        running("health-"+rank, "w1_health.py")
        return "OK"
    addresses = map(ipaddress.ip_address, sp.check_output(["hostname", "-I"], text=True).split())
    ips = {ip for ip in addresses if ip in network and ip not in reserved}
    require(len(ips) == 1 and (master_ip in ips) == (rank == "0"), "Unexpected worker IP")
    warm = ["python3", "-B", source/"warm_weights.py", "--reserve-gib", "64",
            "--model", "../main/models/Qwen3-235B-A22B", "--workers"]
    reads = [launch("read-"+rank, warm+["12"], f"read-{rank}.log"),
             launch("tail-"+rank, warm+["10", "--tail", "58"], f"tail-{rank}.log")]
    health = launch("health-"+rank, ["python3", "-B", source/"w1_health.py", job, rank],
                    f"health-{rank}.log")
    worker = launch(rank, ["bash", source/"w1_node.sh", name, rank])
    time.sleep(1)
    require(worker.poll() is None and health.poll() is None and
            all(p.poll() in (None, 0) for p in reads), f"Rank {rank} startup failed")
    return "OK"


if mode == "check":
    idle()
    print("OK")
elif mode == "prepare":
    print(prepare())
elif mode == "start":
    print(start())
else:
    raise SystemExit("Unknown mode")
PY

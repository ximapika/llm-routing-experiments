"""Recover W1 only after a verified full replacement of the DLC node set."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import argparse
import fcntl
import hashlib
import json
import os
import re
import shlex
import subprocess
import time

from w1_nodes import ROLES, inventory, sdk_job, target

STATE = Path("state.json")
STOP = Path("STOP")
POLL = 180
NAME = r"w15(?:b|x[0-9a-f]{12})"


def log(*args):
    print(datetime.now(timezone.utc).isoformat(timespec="seconds"), *args, flush=True)


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def generation(doc, job_id, network):
    ips = inventory(doc, job_id, network)
    pods = {p["PodId"].removeprefix(job_id+"-"): p for p in doc["Pods"]}
    result = {}
    for role, ip in ips.items():
        p = pods[role]
        start = datetime.fromisoformat(p["GmtStartTime"].replace("Z", "+00:00"))
        if not p.get("PodUid") or start.tzinfo is None:
            raise ValueError("missing instance identity")
        result[role] = dict(ip=ip, uid=p["PodUid"], start=start.timestamp())
    if len({p["uid"] for p in result.values()}) != len(ROLES):
        raise ValueError("duplicate instance identity")
    return result


def replaced(old, new):
    before = {p["uid"] for p in old.values()}
    return all(new[r]["uid"] not in before and new[r]["start"] > old[r]["start"]
               for r in ROLES)


def attempt(nodes):
    ids = [nodes[r]["uid"] for r in ROLES]
    return "w15x" + hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:12]


def read_nodes():
    job_id, network = target()
    return generation(sdk_job(job_id), job_id, network)


def invoke(mode, rank, nodes, job, previous):
    if STOP.exists():
        raise RuntimeError("supervision stopped")
    role = ROLES[rank]
    host = nodes[role]["ip"]
    job_id, network = target()
    env = dict(MODE=mode, RANK=str(rank), ROLE=role, MASTER=nodes["master-0"]["ip"],
               D=os.environ["W1_NAS_ROOT"], JOB=job, PREV=previous, DLC_JOB_ID=job_id,
               W1_VPC_CIDR=str(network), W1_PLAN_SHA256=os.environ["W1_PLAN_SHA256"])
    # Use one host-key alias per verified pod, even if PAI recycles the IP.
    alias = hashlib.sha256(nodes[role]["uid"].encode()).hexdigest()
    args = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=12",
            "-o", "StrictHostKeyChecking=accept-new", "-o", f"HostKeyAlias={alias}",
            "-o", f"UserKnownHostsFile={Path.cwd()}/known_hosts", host,
            shlex.join(["env", *(k+"="+v for k,v in env.items()), "bash", "-s"])]
    # Authenticate and verify the assigned role before any NAS mutation.
    header = 'set -eu\n[[ $(hostname) == "$DLC_JOB_ID-$ROLE" ]] || exit 87\ncd "$D"\n'
    script = header + Path("w1_rebuild.sh").read_text()
    r = subprocess.run(args, input=script, text=True, capture_output=True, timeout=150)
    result = r.stdout.strip()
    if r.returncode or result not in (("OK", "COMPLETE") if mode == "prepare" else ("OK",)):
        log(job, mode, role, "exit", r.returncode, r.stderr[-300:])
        raise RuntimeError(f"{mode} failed on {role}")
    return result


def fanout(mode, nodes, job, previous):
    with ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(lambda i: invoke(mode, i, nodes, job, previous), range(len(ROLES))))


def record(state):
    save(STATE, state)
    save(Path(state["job"] + ".json"), state)


def reconcile(state, current):
    """A retry after lost SSH acknowledgements uses the same per-generation job."""
    previous = state["job"]
    if current == state["nodes"]:
        if state["phase"] == "running":
            return
        previous = state["previous"]
    elif not replaced(state["nodes"], current):
        log("partial or stale inventory, waiting", previous)
        return
    elif state["phase"] == "preparing":
        previous = state["previous"]
    job = attempt(current)
    if current != state["nodes"]:
        log("new instances", job, {r:p["ip"] for r,p in current.items()})
        fanout("check", current, job, previous)
        if read_nodes() != current:
            raise RuntimeError("instances changed during preflight")
        state = dict(job=job, previous=previous, nodes=current, phase="preparing")
        record(state)
    if state["phase"] == "preparing":
        if invoke("prepare", 0, current, job, previous) == "COMPLETE":
            log("all policies complete")
            STOP.touch()
            return
        state["phase"] = "starting"
        record(state)
    fanout("start", current, job, previous)
    record(dict(state, phase="running"))
    log(job, "launched all workers", previous)


def supervise():
    while not STOP.exists():
        try:
            state = json.loads(STATE.read_text())
            if not re.fullmatch(NAME, state["job"]):
                raise ValueError("unknown attempt")
            current = read_nodes()
            reconcile(state, current)
            save(Path("last.json"), dict(utc=time.time(), success=True))
        except Exception as exc:
            log("will recheck", type(exc).__name__, str(exc)[:160])
            save(Path("last.json"), dict(utc=time.time(), success=False))
        for _ in range(POLL):
            if STOP.exists():
                return
            time.sleep(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adopt")
    parser.add_argument("--hosts", nargs=12)
    args = parser.parse_args()
    try:
        job_id, _ = target()
    except ValueError as exc:
        parser.error(str(exc))
    if not Path(os.environ.get("W1_NAS_ROOT", "")).is_absolute():
        parser.error("Set W1_NAS_ROOT to the absolute NAS workspace path")
    if not re.fullmatch(r"[0-9a-f]{64}", os.environ.get("W1_PLAN_SHA256", "")):
        parser.error("Set W1_PLAN_SHA256 to the verified baseline plan digest")
    os.umask(0o077)
    with Path("supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.adopt:
            if not re.fullmatch(NAME, args.adopt) or STATE.exists():
                parser.error("invalid job or existing state")
            nodes = read_nodes()
            if args.hosts != [nodes[r]["ip"] for r in ROLES]:
                parser.error("current roster differs from the running job")
            record(dict(job=args.adopt, nodes=nodes, phase="running"))
            log("adopted", args.adopt)
        elif STATE.is_file() and not args.hosts:
            log("supervising", job_id)
            supervise()
        else:
            parser.error("adopt an existing job first")


if __name__ == "__main__":
    main()

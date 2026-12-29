"""Record cgroup v1 memory and PID pressure on the shared job volume."""
import csv
from datetime import datetime, timezone
from pathlib import Path
import sys
from time import sleep


def snapshot(root):
    mem = root / "memory"
    stats = dict(line.split() for line in (mem / "memory.stat").read_text().splitlines())
    oom = dict(line.split() for line in (mem / "memory.oom_control").read_text().splitlines())
    data = {name: (mem / ("memory." + name)).read_text().strip()
            for name in ("usage_in_bytes", "max_usage_in_bytes", "limit_in_bytes", "failcnt")}
    data.update({name: stats.get(name) for name in ("total_rss", "total_cache")})
    data.update({name: oom.get(name) for name in ("under_oom", "oom_kill")})
    for name in ("current", "max"):
        data["pids_" + name] = (root / "pids" / ("pids." + name)).read_text().strip()
    return dict(utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), **data)


def monitor(job, rank):
    with (job / f"health-{rank}.csv").open("x", newline="") as f:
        writer = None
        while True:
            row = snapshot(Path("/sys/fs/cgroup"))
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            if (job / "stop").exists() or (job / f"{rank}.status").exists():
                return
            sleep(30)


if __name__ == "__main__":
    monitor(Path(sys.argv[1]), int(sys.argv[2]))

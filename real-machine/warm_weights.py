"""Optional server-side sequential readahead for a cold NAS mount. No model copies."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic
import argparse


def read_shard(path):
    with path.open("rb", buffering=0) as stream:
        buf = bytearray(4*1024*1024)
        while stream.readinto(buf):
            pass
    return path.stat().st_size


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=6,choices=range(1,13))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tail", type=int, help="preload only the last N shards, in reverse")
    parser.add_argument("--reserve-gib", type=int, help="GiB left available beyond the selected model pages")
    args = parser.parse_args()
    paths = sorted(args.model.glob("model-*.safetensors"))
    assert len(paths) == 118
    mem = int(next(l.split()[1] for l in Path("/proc/meminfo").read_text().splitlines()
                   if l.startswith("MemAvailable:"))) * 1024
    if args.tail is not None:
        if not 1 <= args.tail <= len(paths):
            parser.error("invalid tail size")
        paths = list(reversed(paths[-args.tail:]))
    size = sum(p.stat().st_size for p in paths)
    reserve = size // 2 if args.reserve_gib is None else args.reserve_gib * 2**30
    if reserve < 0 or mem < size + reserve:
        raise SystemExit("Insufficient memory for readahead")
    start = monotonic()
    total = 0
    with ThreadPoolExecutor(args.workers) as pool:
        for i, size in enumerate(pool.map(read_shard, paths),1):
            total += size
            if i%10 == 0 or i in (1,len(paths)):
                print(i, "files", round(total / 1e9 / (monotonic()-start), 2), "GB/s", flush=True)

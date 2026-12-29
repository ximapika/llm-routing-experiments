"""Read the exact anonymous A100 W1 package without sending source text or IDs.

The controller uses the original prefix IDs and precomputed E3 random draws.
Each TP worker expands those same pages into token IDs once before timing.
"""
from __future__ import annotations

from array import array
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import simulation
from simulator.constants import PAGE
from simulator.frontier_cache import PageRequest
from simulator.matrix import SEEDS


# Frozen single-window anonymous package and the 10 masks in sampling_check.csv.
PACKAGE_SHA256 = "e1fe7b9ad82301151272ba1094ff0d945fdbaf8a766bedd6773ca5affa2bde70"
MASK_SHA256 = "c2f6a01c926cb203c389884f23395820c3d6de41b354aaa0a41020a6c36ec280"
# Match picks512.py: sample the 20-minute source before slicing the final
# 15 minutes. The trial begins cold at 10:35, with 120 s of warmup.
OFFSET_MS = 300_000
WINDOW_MS = 900_000
WARMUP_MS = 120_000
SAMPLE = 5
COHORT = (3585, 3137, 86112902, 75140212, 744576)
STAGES = ("tie", "service", "bucket")
_default_uniform = simulation.uniform


def package_info(folder):
    info = json.loads((Path(folder) / "w1.json").read_text())
    header = json.dumps(info, sort_keys=True, separators=(",", ":"), allow_nan=False)
    digest = hashlib.sha256(header.encode()).hexdigest()
    if digest != PACKAGE_SHA256:
        raise ValueError("Unknown W1 input package")
    return info, digest


def sample_mask(folder):
    import numpy as np

    path = Path(folder)/"keep.npy"
    if hashlib.sha256(path.read_bytes()).hexdigest() != MASK_SHA256:
        raise ValueError("Expected the 10 archived prefix-group masks")
    masks = np.load(path, allow_pickle=False)
    if masks.shape != (10,6057) or masks.dtype != np.bool_:
        raise ValueError("Invalid W1 mask")
    return masks[SAMPLE]


def _trial_mask(folder, arrivals):
    """Retain source indices for both worker prompts and controller draws."""
    mask = sample_mask(folder)
    return mask & (arrivals >= OFFSET_MS) & (arrivals < OFFSET_MS + WINDOW_MS)


def _package(folder):
    import numpy as np

    path = Path(folder)
    info, _ = package_info(path)
    archive = path / "w1.npz"
    if (hashlib.sha256(archive.read_bytes()).hexdigest() != info["sha256"]
            or tuple(SEEDS) != tuple(range(7,98,10))
            or tuple(info["stages"]) != STAGES or PAGE != 16):
        raise ValueError("Expected the original anonymous A100 W1 package and seed order")
    return np.load(archive, allow_pickle=False), info["profiles"][0]["windows"]


@dataclass(frozen=True)
class W1Request(PageRequest):
    seed: int = 7
    draws: tuple[float, ...] = ()


def uniform(seed, req, stage):
    if not isinstance(req, W1Request):
        return _default_uniform(seed, req, stage)
    if seed != req.seed:
        raise ValueError("Wrong seed for frozen W1 routing draws")
    return req.draws[STAGES.index(stage)]


def install_draws(rows):
    """Match the replay adapter, including modules that import uniform by value."""
    from simulator.policies.engine import tps

    if not rows or not all(isinstance(r, W1Request) and len(r.draws) == 3 for r in rows):
        raise ValueError("Expected W1 rows with archived random draws")
    simulation.uniform = tps.uniform = uniform
    for name in ("live_policy", "audit"):
        if name in sys.modules:
            sys.modules[name].uniform = uniform


def load_window(path, window, seed=7, *, full=False):
    """Return rebased trial rows, or all unsampled source rows for index verification."""
    if window != 0 or seed not in SEEDS:
        raise ValueError("Unknown W1 window or seed")
    archive, windows = _package(path)
    if window >= len(windows):
        archive.close()
        raise ValueError("Window absent from W1 package")
    info = windows[window]
    with archive:
        prefix = f"w{window}_"
        data = {k[len(prefix):]: archive[k] for k in archive.files if k.startswith(prefix)}
    offsets = data["offsets"]
    draws = data["draws"][SEEDS.index(seed)]
    rows = []
    for i, at in enumerate(data["at"]):
        n, out = map(int, data["lengths"][i])
        pages = array("I")
        pages.frombytes(data["pages"][offsets[i]:offsets[i+1]].tobytes())
        if sys.byteorder != "little":
            pages.byteswap()
        user = float(data["user_slots"][i])
        affinity, sticky = map(int, data["buckets"][i])
        rows.append(W1Request(f"{window}-{i}", float(at), n, out, pages,
                              None if user < 0 else user, None if affinity < 0 else affinity,
                              None if sticky < 0 else sticky, seed, tuple(map(float, draws[i]))))
    if (len(rows) != info["requests"]
            or sum(r.arrival_ms >= WARMUP_MS for r in rows) != info["scored_requests"]
            or any(len(r.pages) != r.input_tokens//PAGE or r.input_tokens+r.output_tokens > 163840
                   or not 0 <= r.arrival_ms < OFFSET_MS + WINDOW_MS for r in rows)):
        raise ValueError("Invalid A100 W1 geometry or window counts")
    if not full:
        mask = _trial_mask(path, data["at"])
        rows = [replace(r, arrival_ms=r.arrival_ms-OFFSET_MS)
                for r, keep in zip(rows, mask, strict=True) if keep]
        scored = [r for r in rows if r.arrival_ms >= WARMUP_MS]
        if (len(rows),len(scored),sum(r.input_tokens for r in rows),
                sum(r.input_tokens for r in scored),sum(r.output_tokens for r in rows)) != COHORT:
            raise ValueError(f"Invalid W1 sample {SAMPLE} cohort")
    install_draws(rows)
    return rows


def _tokens(page_ids, page_offsets, lengths, window):
    """Generate an injective 16-token representation of each complete page."""
    import numpy as np

    rng = np.random.Generator(np.random.PCG64(7391+window))
    n = int(page_ids.max()) + 1
    table = rng.integers(1000, 130000, size=(n, PAGE), dtype=np.int32)
    # A permutation modulo 2**32 gives every page a unique two-token suffix,
    # including the first page whose first token is used as a cache namespace.
    code = np.arange(n, dtype=np.uint32) * np.uint32(2654435761)
    table[:, -2] = 1000 + (code >> 16)
    table[:, -1] = 1000 + (code & 65535)
    ends = np.cumsum(lengths, dtype=np.int64)
    tokens = np.empty(ends[-1], dtype=np.int32)
    start = 0
    for i, end in enumerate(ends):
        ids = page_ids[page_offsets[i]:page_offsets[i+1]]
        full = start + len(ids)*PAGE
        tokens[start:full] = table[ids].ravel()
        tokens[full:end] = rng.integers(1000, 130000, size=end-full, dtype=np.int32)
        start = end
    return tokens, ends


class TokenBank:
    """Worker-local flat int32 token buffers, ready before the first window."""
    def __init__(self, path):
        self.package = package_info(path)[1]
        self.buffers = []
        archive, windows = _package(path)
        with archive:
            self.selected = _trial_mask(path, archive["w0_at"])
            for window, info in enumerate(windows):
                prefix = f"w{window}_"
                tokens, ends = _tokens(archive[prefix+"pages"], archive[prefix+"offsets"],
                                       archive[prefix+"lengths"][:, 0], window)
                if len(tokens) != info["input_tokens"] or len(ends) != info["requests"]:
                    raise ValueError("Invalid W1 token count")
                self.buffers.append((tokens, ends))

    def prompt(self, rid, epoch):
        """Use a unique epoch per policy run to prevent reuse across cold starts."""
        window, i = map(int, rid.split("-"))
        if window not in range(len(self.buffers)) or i < 0 or type(epoch) is not int or not 0 <= epoch < 512:
            raise ValueError("Invalid W1 prompt key or cache epoch")
        tokens, ends = self.buffers[window]
        if hasattr(self, "selected") and (i >= len(self.selected) or not self.selected[i]):
            raise ValueError(f"Request absent from W1 sample {SAMPLE} trial")
        prompt = tokens[ends[i-1] if i else 0:ends[i]].tolist()
        prompt[0] = 132000 + epoch*2 + window
        return prompt


def verify_index(path, index):
    """Local only. Recompute both fingerprints and all draws from the ID index."""
    from w1.access import _index
    from w1.workload import _canonical

    archive, windows = _package(path)
    archive.close()
    index_rows = _index(Path(index), "qwen3-coder-plus", windows[0]["start_ms"], windows[-1]["end_ms"])
    ordered = sorted(index_rows.values(), key=lambda x: (x[1], x[0]))
    count = 0
    for w, info in enumerate(windows):
        rows = load_window(path, w, full=True)
        fp = hashlib.sha256()
        archive, _ = _package(path)
        with archive:
            draws = archive[f"w{w}_draws"]
        for i, r in enumerate(rows):
            rid, at, n, out = ordered[count]
            if ((r.arrival_ms, r.input_tokens, r.output_tokens)
                    != (at-info["start_ms"], n, out)):
                raise ValueError("Request length or time mismatch")
            fp.update(_canonical([rid, at, n, out, r.user_location, r.affinity_bucket, r.sticky_bucket]))
            fp.update(r.pages)
            source = PageRequest(rid, at, n, out, r.pages)
            for s, seed in enumerate(SEEDS):
                if any(_default_uniform(seed, source, stage) != draws[s,i,j]
                       for j, stage in enumerate(STAGES)):
                    raise ValueError("W1 routing draw mismatch")
            count += 1
        if fp.hexdigest() != info["fingerprint"]:
            raise ValueError("W1 source fingerprint mismatch")
    if len(ordered) != count:
        raise ValueError("W1 source count mismatch")
    return count


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="directory containing w1.npz and w1.json")
    parser.add_argument("--index", type=Path, help="local W1 request index for full draw verification")
    args = parser.parse_args()
    if args.index:
        count = verify_index(args.path, args.index)
        print("Verified source fingerprints and all routing draws", count*len(SEEDS)*len(STAGES))
    bank = TokenBank(args.path)
    for window in range(len(bank.buffers)):
        rows = load_window(args.path, window)
        print("W1 window", window, "requests", len(rows), "scored",
              sum(r.arrival_ms >= WARMUP_MS for r in rows),
              "input tokens", sum(r.input_tokens for r in rows))

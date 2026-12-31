"""Load the frozen W2 single-window radix paths and paired E3 draws for TP8."""
from __future__ import annotations

from array import array
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import simulation
from simulator.constants import PAGE, PREFILL_BLOCK
from simulator.frontier_cache import PageRequest
from simulator.matrix import SEEDS
from w1_input import _tokens


SAMPLE, SEED = 7, 17
OFFSET_MS, WINDOW_MS, WARMUP_MS = 0, 900_000, 120_000
COHORT = (2574, 2215, 91_668_054, 79_086_009, 2574)
STAGES = ("tie", "service", "bucket")
PACKAGE_SHA256 = "6a2d3390115f970b4848480916623e156eee3a23886e0f8607a4533614e0e515"
# Unlike W1, W2 arrives already sampled. The manifest hashes the selected
# radix trees across all ten samples; no additional keep mask is applied.
MASK_SHA256 = "4c325b27408e6b6ea8d89a61d0a2afcb96f832d2f91fb02b31c892d33a35119d"
_default_uniform = simulation.uniform


def package_info(folder):
    info = json.loads((Path(folder) / "w2.json").read_text())
    header = json.dumps(info, sort_keys=True, separators=(",", ":"), allow_nan=False)
    digest = hashlib.sha256(header.encode()).hexdigest()
    if digest != PACKAGE_SHA256 or info["prefix_sha256"] != MASK_SHA256:
        raise ValueError("Unknown W2 trace package")
    return info, digest


def _pages(lengths, indexes, paths):
    """Expand each radix edge once. Ends are absolute depths in 256-token blocks.

    Even a full 16-token vLLM page inside the final incomplete 256-token
    block must be private. Only complete W2 blocks carry shared identity.
    """
    import numpy as np

    if (len(indexes) != len(lengths) + 1 or indexes[0] != 0 or indexes[-1] != len(paths)
            or (np.diff(indexes) < 0).any()):
        raise ValueError("Invalid W2 path offsets")
    offsets = np.cumsum(np.r_[0, lengths // PAGE], dtype=np.int64)
    pages = np.empty(offsets[-1], dtype=np.uint32)
    segments = {}
    next_id = 0
    for i, n in enumerate(lengths):
        start = int(offsets[i])
        prev, depth = -1, 0
        for segment, end in paths[indexes[i]:indexes[i+1]]:
            segment, end = int(segment), int(end)
            if segment < 0 or not depth < end <= n // PREFILL_BLOCK:
                raise ValueError("Invalid W2 segment depth")
            size = (end - depth) * (PREFILL_BLOCK // PAGE)
            if segment not in segments:
                ids = np.arange(next_id, next_id + size, dtype=np.uint32)
                segments[segment] = prev, depth, end, ids
                next_id += size
            parent, begin, stop, ids = segments[segment]
            if (parent, begin, stop) != (prev, depth, end):
                raise ValueError("Inconsistent W2 radix edge")
            pages[start:start+size] = ids
            start += size
            prev, depth = segment, end
        if depth != n // PREFILL_BLOCK:
            raise ValueError("Missing complete W2 prefix blocks")
        tail = int(offsets[i+1]) - start
        pages[start:start+tail] = np.arange(next_id, next_id + tail, dtype=np.uint32)
        next_id += tail
    return pages, offsets


def _package(folder):
    import numpy as np

    meta, _ = package_info(folder)
    path = Path(folder) / "w2.npz"
    if (hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"]
            or tuple(meta["stages"]) != STAGES or tuple(SEEDS) != tuple(range(7, 98, 10))
            or (PAGE, PREFILL_BLOCK, array("I").itemsize) != (16, 256, 4)):
        raise ValueError("Unexpected W2 data, draw order or page geometry")
    profile = meta["profiles"][SAMPLE]
    spec = profile["spec"]
    if (spec["sample_seed"], spec["sample_denominator"], spec["window_ms"],
            spec["warmup_ms"], spec["windows"]) != (SAMPLE, 41, WINDOW_MS, WARMUP_MS, 1):
        raise ValueError("Unexpected W2 single-window sampling configuration")
    with np.load(path, allow_pickle=False) as src:
        at, lengths, draws, indexes, paths = (
            src[f"s{SAMPLE}_w0_{k}"] for k in ("at", "lengths", "draws", "indexes", "paths"))
    if (at.shape != lengths.shape or not np.all((at >= 0) & (at < WINDOW_MS))
            or not np.all(np.diff(at) >= 0) or not np.all((lengths > 0) & (lengths < 163_840))
            or draws.shape != (len(SEEDS), len(at), len(STAGES))
            or not np.all((draws >= 0) & (draws < 1))):
        raise ValueError("Invalid W2 lengths, order or random draws")
    scored = lengths[at >= WARMUP_MS]
    counts = (len(at), len(scored), int(lengths.sum()), int(scored.sum()), len(at))
    if counts != COHORT:
        raise ValueError(f"Unexpected W2 sample {SAMPLE} cohort: {counts}")
    pages, offsets = _pages(lengths, indexes, paths)
    return at, lengths, draws, pages, offsets


@dataclass(frozen=True)
class W2Request(PageRequest):
    seed: int = SEED
    draws: tuple[float, ...] = ()


def uniform(seed, req, stage):
    if not isinstance(req, W2Request):
        return _default_uniform(seed, req, stage)
    if seed != req.seed:
        raise ValueError("Wrong seed for frozen W2 routing draws")
    return req.draws[STAGES.index(stage)]


def install_draws(rows):
    if not rows or not all(isinstance(r, W2Request) and len(r.draws) == 3 for r in rows):
        raise ValueError("Expected W2 rows with archived random draws")
    simulation.uniform = uniform
    if "live_policy" in sys.modules:
        sys.modules["live_policy"].uniform = uniform


def load_window(path, window=0, seed=SEED):
    """Keep the exact W2 kernel input order, including simultaneous arrivals."""
    if window != 0 or seed not in SEEDS:
        raise ValueError("Unknown W2 window or seed")
    at, lengths, draws, pages, offsets = _package(path)
    selected = draws[SEEDS.index(seed)]
    rows = []
    for i, t in enumerate(at):
        ids = array("I")
        ids.frombytes(pages[offsets[i]:offsets[i+1]].tobytes())
        rows.append(W2Request(f"0-{i}", float(t), int(lengths[i]), 1, ids,
                              seed=seed, draws=tuple(map(float, selected[i]))))
    install_draws(rows)
    return rows


class TokenBank:
    """Prepare all worker prompts before timing. Each trial has its own first token."""
    def __init__(self, path):
        _, lengths, _, pages, offsets = _package(path)
        self.tokens, self.ends = _tokens(pages, offsets, lengths, 0)
        self.package = PACKAGE_SHA256

    def prompt(self, rid, epoch):
        window, i = map(int, rid.split("-"))
        if window != 0 or not 0 <= i < len(self.ends) or type(epoch) is not int or not 0 <= epoch < 512:
            raise ValueError("Invalid W2 prompt key or cache epoch")
        prompt = self.tokens[self.ends[i-1] if i else 0:self.ends[i]].tolist()
        prompt[0] = 132000 + 2 * epoch
        return prompt


if __name__ == "__main__":
    rows = load_window(sys.argv[1])
    bank = TokenBank(sys.argv[1])
    print("W2 sample", SAMPLE, "seed", SEED, "cohort", COHORT,
          "longest prompt", max(r.input_tokens for r in rows),
          "worker tokens", len(bank.tokens))

"""Fit the pinned Frontier CPU predictor and export single-engine timing tables."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from simulator.frontier.time import DEVICE, GRID, MIXED

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "third_party" / "Frontier"
OUTPUT = ROOT / "artifacts" / "timing"
REVISION = "6bf5e3412b0af26a3df3b78947fc60a70b3db8b2"


def check_source(source: Path):
    if not (source / "frontier/simulator.py").is_file():
        raise ValueError("Frontier source is missing. Run git submodule update --init third_party/Frontier")
    if (source / ".git").exists():
        head = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True)
        if head.strip() != REVISION:
            raise ValueError(f"Expected Frontier revision {REVISION}, got {head.strip()}")
        diff = subprocess.run(["git", "-C", str(source), "diff", "--quiet", "HEAD", "--"])
        if diff.returncode:
            raise ValueError("Expected unmodified Frontier source files")
    else:
        print(f"Source has no Git metadata. Assuming Frontier {REVISION}.", file=sys.stderr)


def export(source: Path, output: Path, *, h20_profiles: Path | None = None):
    source, output = source.resolve(), output.resolve()
    check_source(source)
    if output.is_relative_to(source):
        raise ValueError("Choose an output directory outside the Frontier source tree")
    extra_args = []
    outputs = [GRID, DEVICE, MIXED]
    if h20_profiles is not None:
        from simulator.frontier.h20 import profile_inputs

        if output == OUTPUT.resolve():
            raise ValueError("Use --output to keep H20 tables separate from artifacts/timing")
        profiles = h20_profiles.resolve()
        profile_inputs(profiles)
        extra_args.append(str(profiles))
        outputs.append("frontier_validation.json")
    gpu = "H20" if h20_profiles is not None else "H200"
    for name in (GRID, DEVICE, MIXED):
        existing = output / name
        if existing.exists() and json.loads(existing.read_bytes()).get("gpu") != gpu:
            raise ValueError(f"Refusing to overwrite non-{gpu} table {existing}")
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory(dir=output) as staged:
        work = Path(tmp).resolve()
        env = dict(os.environ, VIDUR_DISABLE_WANDB="1", WANDB_DISABLED="true", WANDB_MODE="disabled",
                   CUDA_VISIBLE_DEVICES="", XDG_CACHE_HOME=str(work / "xdg"), MPLCONFIGDIR=str(work / "mpl"),
                   OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   NUMEXPR_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
        # Isolate the upstream predictor and its caches from the replay process.
        subprocess.run([sys.executable, "-I", "-B", "-u", str(Path(__file__).with_name("_fit.py")),
                        str(source), staged, REVISION, *extra_args], check=True, cwd=work, env=env)
        for name in outputs:
            (Path(staged) / name).replace(output / name)
            print(f"Wrote {output / name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE, help="Frontier checkout (default: third_party/Frontier)")
    parser.add_argument("--output", type=Path, default=OUTPUT, help="output directory (default: artifacts/timing)")
    parser.add_argument("--h20-profiles", type=Path,
                        help="fit H20 using only verified Frontier generations under this directory")
    args = parser.parse_args()
    try:
        export(args.source, args.output, h20_profiles=args.h20_profiles)
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Export failed: {error}\n")


if __name__ == "__main__":
    main()

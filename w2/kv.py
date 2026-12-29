"""Compare W2's original request sampling to matched long-prefix group sampling."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

from simulator.modes import add_options, scenarios
from tools.experiment import replay_timing
from . import run
from .blocking import blocking_summary
from .kv_sample import METHOD, paired_samples
from .workload import LONG, Spec, add_arguments, read_windows, resolve_trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    add_options(parser)
    parser.set_defaults(output=Path("artifacts/w2-kv"), mode="e3")
    parser.add_argument("--samples", type=int, default=1, help="Number of consecutive sampling seeds")
    parser.add_argument("--candidates", type=int, default=128, help="Traffic-only candidates per window")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--services", type=int, choices=(6, 9), default=9,
                        help="Six or nine services, two TP8 engines each (96 or 144 GPUs)")
    parser.add_argument("--timing-dir", type=Path)
    args = parser.parse_args()
    if min(args.samples, args.workers, args.candidates) < 1:
        parser.error("Expected positive samples, workers and candidates")
    trace, args.start_ms = resolve_trace(args.trace, args.start_ms, args.window_ms)
    spec = Spec.from_args(args)
    base = replace(run.CONFIG, policy=replace(run.CONFIG.policy, weights=(1.,) * args.services))
    try:
        cases = scenarios(args, base)
        timing = replay_timing(args)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    seeds = range(args.sample_seed, args.sample_seed + args.samples)
    rows, excluded = read_windows(trace, spec)
    for current, pairs, audit in paired_samples(rows, excluded, spec, seeds, args.candidates):
        grouped = dict(method=METHOD, long_threshold=LONG, group_prefix_tokens=LONG,
                       shorter="same_request_id_bottom_k_as_control", candidates=args.candidates,
                       selection=audit["selection"])
        for mode, config, _ in cases:
            scenario = mode if args.services == 9 else mode + "-96gpu"
            folder = args.output / scenario / f"sample-{current.sample_seed}"
            folder.mkdir(exist_ok=True, parents=True)
            (folder / "audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
            for label, data, sampling in zip(("control", "grouped"), pairs, (None, grouped)):
                print(f"Sampling seed {current.sample_seed}: {label}", flush=True)
                run.sweep(data, current, args.workers, timing, folder / label,
                          mode=mode, config=config, observer=blocking_summary, sampling=sampling)
            print(f"Completed {folder}", flush=True)


if __name__ == "__main__":
    main()

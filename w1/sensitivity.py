"""Paired W1 timing sensitivity for Cache and Balanced with the same Cache engine."""
from argparse import ArgumentParser
import csv
from dataclasses import replace
from pathlib import Path

from simulator.policies.engine import CACHE
from simulator.policies.service import LABELS
from . import run


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/revision/w1/sensitivity.csv"))
    args = parser.parse_args()
    trace, start = run.resolve_trace(run.TRACE_DIR, None, run.WINDOW, model=run.DEFAULT_MODEL)
    index = run.TRACE_DIR / "index" / "requests.jsonl.gz"
    data = run.load_windows(trace, start, run.WINDOW, run.WARM, model=run.DEFAULT_MODEL,
                            index_path=index if index.is_file() else None)
    rows = []
    for period, delay in ((500, 0), (2000, 0), (1000, 100)):
        policy = replace(run.CONFIG.policy, revised=True, estimated=True, reported=True,
                         report_ms=period, report_delay_ms=delay)
        config = replace(run.CONFIG, policy=policy)
        run._init(data, run.WARM, run.DEFAULT_TIMING_DIR, True, config)
        for route in ("cache_aware", "cache_aware_balanced"):
            for seed in run.SEEDS:
                result = run._worker((route, CACHE, seed))
                rows.append(dict(report_ms=period, report_delay_ms=delay, routing=LABELS[route],
                                 engine="Cache", seed=seed, **result["metrics"]))
            print(f"W1 period={period} delay={delay} {LABELS[route]} complete", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

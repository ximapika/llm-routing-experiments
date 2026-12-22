"""Common steps for the one-command experiment entry points."""
from pathlib import Path

from simulator.frontier.time import DEFAULT_TIMING_DIR, DEVICE, GRID, MIXED, timing_metadata


def check_timing(directory: Path, *, auto_fit: bool):
    files = [directory / name for name in (GRID, DEVICE, MIXED)]
    if not all(p.is_file() for p in files):
        if auto_fit and directory == DEFAULT_TIMING_DIR and not any(p.exists() for p in files):
            from simulator.frontier.export import SOURCE, export
            print("Preparing the CPU timing tables from Frontier...", flush=True)
            export(SOURCE, directory)
        else:
            raise ValueError("Missing timing table(s). Run python -m simulator.frontier.export "
                             "or use --timing-dir with a complete set of tables.")
    timing_metadata(directory)


def report_results(workload: str, output: Path):
    from metrics.plot import draw
    from metrics.report import read_results, write_report

    sweep = read_results(output / "results.json", workload)
    write_report(sweep, output)
    print(f"Wrote matrices to {output / 'report.md'}")
    if workload == "W1":
        ready = all(sweep.pooled[p]["tpot_p90_ms"] is not None for p in sweep.ranked)
        missing = "at least one scored output with two or more tokens"
    else:
        ready = all(sweep.bands[b][p]["ttft_p90_ms"] is not None
                    for b in ("short", "long") for p in sweep.ranked)
        missing = "scored requests in both the short and long groups"
    if not ready:
        print(f"Skipped {workload} scatter plot. It requires {missing}.")
        return
    draw(sweep, output)
    print(f"Wrote {workload} PDF, PNG and coordinates to {output}")

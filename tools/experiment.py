"""Common steps for the one-command experiment entry points."""
import json
import multiprocessing
from pathlib import Path
import sys

from simulator.frontier.native import NativeTiming

from simulator.frontier.time import DEFAULT_TIMING_DIR, DEVICE, GRID, MIXED, timing_metadata


def replay_timing(args, *, auto_fit=False):
    """Fit once in the parent. No timing tables are opened on the native path."""
    if args.a100_fit_work is None:
        directory = args.timing_dir or DEFAULT_TIMING_DIR
        check_timing(directory, auto_fit=auto_fit)
        return directory
    if args.timing_dir is not None:
        raise ValueError("Choose either --a100-fit-work or --timing-dir")
    from simulator.frontier.profiles.a100.refit import make_timing
    options = {} if args.frontier_source is None else {"source": args.frontier_source}
    return make_timing(args.a100_fit_work, **options)


def replay_context(source):
    if not isinstance(source, NativeTiming):
        return multiprocessing.get_context("spawn")
    # A fitted predictor can contain non-picklable callbacks. Never fork a
    # process with a live numerical worker pool.
    if sys.platform != "linux" or len(list(Path("/proc/self/task").iterdir())) != 1:
        raise ValueError("Use --workers 1 or a single-threaded Linux parent for native Frontier")
    return multiprocessing.get_context("fork")


def replay_metadata(source):
    if not isinstance(source, NativeTiming):
        return timing_metadata(source)
    result = dict(gpu=source.gpu, timing_backend="frontier_native", interpolation=False,
                  frontier_commit=None)
    if source.reference_sha256 is not None:
        from simulator.frontier.profiles.a100.refit import HERE, EVIDENCE
        if source.gpu != "A100" or source.reference_sha256 != EVIDENCE:
            raise ValueError("Unknown native timing profile")
        reference = json.loads((HERE / "reference.json").read_bytes())
        result.update(frontier_commit=reference["frontier_commit"], reference_sha256=EVIDENCE,
                      gpu_kv_tokens=reference["gpu_kv_tokens"], decoder=reference["decoder"])
    return result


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
    try:
        from metrics.plot import draw
    except ModuleNotFoundError as exc:
        if exc.name != "matplotlib":
            raise
        print(f"Skipped {workload} scatter plot because Matplotlib is unavailable. "
              f"With Matplotlib installed, run python -m {workload.lower()}.plot "
              f'--results "{output / "results.json"}" --output "{output}"', file=sys.stderr)
        return
    draw(sweep, output)
    print(f"Wrote {workload} PDF, PNG and coordinates to {output}")

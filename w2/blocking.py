"""Short-request waiting and concurrent long prefills in W2 replay output."""
from bisect import bisect_right
from collections import defaultdict
from itertools import accumulate
from math import fsum

from .workload import LONG, SHORT


class _LongPrefills:
    """Count the union of long-prefill intervals, even with shared steps."""

    def __init__(self, spans):
        merged = []
        for a, b in sorted(spans):
            # Adjacent but disjoint requests stay separate for direct().
            if merged and a < merged[-1][1]:
                merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
            else:
                merged.append((a, b))
        self.starts = [a for a, _ in merged]
        self.ends = [b for _, b in merged]
        self.elapsed = list(accumulate((b - a for a, b in merged), initial=0.0))

    def through(self, time):
        """Cumulative long-prefill time, including a partially elapsed prefill."""
        i = bisect_right(self.ends, time)
        elapsed = self.elapsed[i]
        if i < len(self.starts) and self.starts[i] < time:
            elapsed += time - self.starts[i]
        return elapsed

    def direct(self, admitted, start):
        # The kernel reuses the completion timestamp for the next launch.
        i = bisect_right(self.ends, start) - 1
        if i >= 0 and self.ends[i] == start:
            return start - max(admitted, self.starts[i])
        return 0.0


def _summarize(result, name, waits, overlaps):
    n = len(waits)
    rank = (n * 90 - 1) // 100  # W2 nearest rank, including zero waits.
    total, busy = fsum(waits), fsum(overlaps)
    result[name + "_mean_ms"] = total / n if n else None
    result[name + "_p90_ms"] = sorted(waits)[rank] if n else None
    result[name + "_long_overlap_mean_ms"] = busy / n if n else None
    result[name + "_long_overlap_p90_ms"] = sorted(overlaps)[rank] if n else None
    result[name + "_long_overlap_pct"] = 100 * busy / total if total else (0.0 if n else None)
    result[name + "_long_overlap_req_pct"] = 100 * sum(t > 0 for t in overlaps) / n if n else None


def blocking_summary(data_jobs, spec):
    """Pool short arrivals across windows, retaining their full waits through drain.

    Each window is independent. Before admission the final engine is known
    only in hindsight, so its concurrent work describes overlap, not causation.
    After admission the short request is assigned to that engine.
    Direct overlap covers the last long-prefill interval ending at the short launch.

    Means and request percentages include every scored short request. Time
    percentages divide summed overlap by summed wait for the named interval.
    """
    waits, before, after = [], [], []
    overlaps, early, late, direct = [], [], [], []
    for data, jobs in data_jobs:
        if len(data.arrival) != len(jobs) or len(data.lengths) != len(jobs):
            raise ValueError("W2 input and replay lengths differ")
        spans = defaultdict(list)
        short = []
        for arrival, length, job in zip(data.arrival, data.lengths, jobs):
            engine = (int(job["service"]), int(job["engine"]))
            start = float(job["prefill_start"])
            if length >= LONG:
                # Warmup jobs can occupy the engine during scored waits.
                spans[engine].append((start, float(job["first"])))
            elif length <= SHORT and spec.warmup_ms <= arrival < spec.window_ms:
                short.append((engine, float(arrival), float(job["admitted"]), start))

        history = {engine: _LongPrefills(values) for engine, values in spans.items()}
        for engine, arrival, admitted, start in short:
            queued, assigned = admitted - arrival, start - admitted
            waits.append(start - arrival)
            before.append(queued)
            after.append(assigned)
            timeline = history.get(engine)
            pre = post = previous = 0.0
            if timeline:
                at_admission = timeline.through(admitted)
                # Bound subtraction roundoff by each interval's duration.
                pre = min(queued, at_admission - timeline.through(arrival))
                post = min(assigned, timeline.through(start) - at_admission)
                previous = timeline.direct(admitted, start)
            early.append(pre)
            late.append(post)
            overlaps.append(pre + post)
            direct.append(previous)

    n = len(waits)
    result = dict(short_n=n,
                  short_direct_long_pct=100 * sum(t > 0 for t in direct) / n if n else None,
                  short_direct_long_mean_ms=fsum(direct) / n if n else None)
    _summarize(result, "short_wait", waits, overlaps)
    _summarize(result, "short_pre_admit", before, early)
    _summarize(result, "short_post_admit", after, late)
    return result

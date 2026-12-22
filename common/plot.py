"""Draw paired latency measurements. Only aggregated metrics are needed."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.path import Path as LinePath
from matplotlib.ticker import LogLocator, MaxNLocator, StrMethodFormatter
from matplotlib.transforms import Bbox
import numpy as np

from .report import read_results

ORANGE, BLUE, INK = "#bd4007", "#184f7c", "#1c2630"
LABELS = {
    "W1": ("P90 TTFT (s)", "P90 TPOT (ms/token)", "ttft_p90_s", "tpot_p90_ms_per_token"),
    "W2": ("Short requests: P90 TTFT (s)", "Long requests: P90 TTFT (s)",
           "short_ttft_p90_s", "long_ttft_p90_s"),
}


def coordinates(sweep):
    points = {}
    for pair in sweep.ranked:
        if sweep.workload == "W1":
            metrics = sweep.pooled[pair]
            if metrics["tpot_p90_ms"] is None:
                raise ValueError("W1 needs scored requests with at least two output tokens")
            x, y = metrics["ttft_p90_ms"] / 1000, metrics["tpot_p90_ms"]
        else:
            short, long = [sweep.bands[k][pair]["ttft_p90_ms"] for k in ("short", "long")]
            if short is None or long is None:
                raise ValueError("W2 needs both short (<=2048) and long (>=32768) scored requests")
            x, y = short / 1000, long / 1000
        if x <= 0 or y <= 0:
            raise ValueError("Expected positive latency measurements")
        points[pair] = (x, y)
    return points


def pareto(points):
    """Minimize both coordinates at full precision, keeping exact ties."""
    return {p for p, (x, y) in points.items()
            if not any(u <= x and v <= y and (u < x or v < y) for u, v in points.values())}


def detail_points(points):
    # Pick a low-latency region using both empirical marginal ranks. This
    # keeps the figure usable when a replay changes the scale of either axis.
    xy = np.array(list(points.values()))
    score = np.max([np.searchsorted(np.sort(a), a) for a in xy.T], axis=0)
    cutoff = sorted(score)[min(8, len(score) - 1)]
    return {p: points[p] for p, rank in zip(points, score) if rank <= cutoff}


def panel(ax, points, front, xlabel, ylabel):
    for axis, name, values in zip((ax.xaxis, ax.yaxis), ("x", "y"), zip(*points.values())):
        if max(values) / min(values) > 20:
            getattr(ax, f"set_{name}scale")("log")
            if max(values) / min(values) < 100:
                axis.set_major_locator(LogLocator(subs=(1, 2, 5)))
                axis.set_major_formatter(StrMethodFormatter("{x:g}"))
        else:
            axis.set_major_locator(MaxNLocator(nbins=5))
            axis.get_major_formatter().set_useOffset(False)
    for selected, marker, color in ((False, "o", BLUE), (True, "D", ORANGE)):
        xy = [val for p, val in points.items() if (p in front) == selected]
        if xy:
            ax.scatter(*zip(*xy), marker=marker, color=color, s=23 if selected else 18,
                       linewidth=0.6, edgecolors="white", zorder=3)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.margins(x=0.11, y=0.15)
    ax.tick_params(length=3, width=0.65)
    ax.spines[["top", "right"]].set_visible(False)


def annotate(ax, points, front, limit):
    """Place labels in free space, keeping coincident points at their true locations."""
    renderer = ax.figure.canvas.get_renderer()
    bounds = ax.get_window_extent().padded(-2)
    locations = {k: ax.transData.transform(v) for k, v in points.items()}
    taken = [Bbox.from_bounds(x-4, y-4, 8, 8) for x, y in locations.values()]
    seen = set()
    boxes, lines = [], []
    priority = sorted(points, key=lambda p: (p not in front, p[1] != "Cache", points[p]))
    for pair in priority:
        if len(seen) >= limit or points[pair] in seen:
            continue
        x, y = locations[pair]
        color = ORANGE if pair in front else INK
        label = ax.text(0, 0, " × ".join(pair), color=color, fontsize=8, va="center")
        for dx, dy in [(xoff, yoff) for yoff in (14, -14, 30, -30, 46, -46, 64, -64)
                       for xoff in (13, -13)]:
            label.set_ha("left" if dx > 0 else "right")
            end = ax.transData.inverted().transform((x+dx, y+dy))
            label.set_position(end)
            box = label.get_window_extent(renderer).padded(2)
            leader = LinePath([(x, y), (x + dx, y + dy)])
            if (bounds.contains(*box.p0) and bounds.contains(*box.p1)
                    and not any(rect.overlaps(box) for rect in taken)
                    and not any(leader.intersects_bbox(old) for old in boxes)
                    and not any(line.intersects_bbox(box) for line in lines)):
                boxes.append(box)
                lines.append(leader)
                ax.annotate("", points[pair], xytext=end,
                            arrowprops=dict(arrowstyle="-", color=color, lw=0.55, shrinkB=4))
                taken.append(box)
                seen.add(points[pair])
                break
        else:
            label.remove()


def draw(sweep, output):
    points = coordinates(sweep)
    front = pareto(points)
    detail = detail_points(points)
    output.mkdir(parents=True, exist_ok=True)
    xlab, ylab, xcol, ycol = LABELS[sweep.workload]
    stem = "w1-ttft-tpot-p90" if sweep.workload == "W1" else "w2-short-long-ttft-p90"
    with (output / "latency_p90.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["routing", "engine", xcol, ycol, "pareto", "in_detail"])
        for p, xy in points.items():
            writer.writerow([*p, *xy, p in front, p in detail])

    with plt.rc_context({"font.family": "DejaVu Serif", "font.size": 9, "axes.linewidth": 0.65,
                         "axes.labelcolor": INK, "pdf.fonttype": 42, "axes.edgecolor": INK}):
        fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.45), dpi=110)
        fig.subplots_adjust(left=0.085, bottom=0.17, right=0.98, top=0.79, wspace=0.32)
        for ax, group, title in zip(axes, (points, detail), ("All ranked strategies", "Low-latency detail")):
            panel(ax, group, front, xlab, ylab)
            ax.set_title(title, fontsize=10, pad=8)
        items = [Line2D([], [], color=c, marker=m, linestyle="", markersize=5, label=l)
                 for c, m, l in [(ORANGE, "D", "Pareto-optimal"), (BLUE, "o", "Other strategies")]]
        fig.legend(handles=items, loc="upper center", ncol=2, frameon=False, handletextpad=0.2)
        if sweep.timing == "demo":
            fig.text(0.99, 0.957, "Synthetic example", ha="right", va="center", fontsize=8, color="#606871")
        fig.canvas.draw()
        annotate(axes[0], points, front, 4)
        annotate(axes[1], detail, front, 5)
        for ext in ("pdf", "png"):
            fig.savefig(output / f"{stem}.{ext}", dpi=600, bbox_inches="tight", pad_inches=0.07,
                        metadata={"CreationDate": None} if ext == "pdf" else None)
        plt.close(fig)


def main(workload):
    parser = argparse.ArgumentParser(description=f"Plot ranked {workload} P90 pairs")
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    draw(read_results(args.results, workload), args.output)
    print(f"Wrote {workload} PDF, PNG and coordinates to {args.output}")

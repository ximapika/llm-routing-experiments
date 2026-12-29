"""Draw the A100 W1 0.80× and W2 1/41 figures from archived report CSVs.

Run from the repository root with python -B tools/a100_plot.py. The layout follows
results/w2-kv/e3-96gpu/grouped/w2-short-long-ttft-p90.png, including its inset.
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from metrics import plot
from metrics.report import comparable
from matplotlib import font_manager, pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, NullFormatter, StrMethodFormatter

OUT = ROOT / "results" / "a100"
# Published page size and annotation positions in typographic points, measured
# from the lower left. Measurements themselves are always in data coordinates.
PAGE = (408, 263)
MAIN = (40, 31, 356, 211)
INK, BLUE, ORANGE, BORDER = "#15191d", "#174d78", "#c1430a", "#78848b"
CASES = {
    "W1": {
        "stem": "w1-ttft-tpot-p90", "level": 80, "count": 56,
        "axes": plot.LABELS["W1"][:2],
        "limits": (1.4, 1900, 24, 215),
        "major": ((2, 10, 100, 1000), (40, 80, 120, 160, 200)),
        "minor": ((5, 20, 50, 200, 500), ()),
        "inset": (145, 141, 153, 96),
        "zoom": (1.84, 3.52, 37, 65),
        "zmajor": ((2, 2.5, 3, 3.5), (40, 50, 60)),
        "zminor": ((), ()),
        "caption": (76, 40),
        "labels": [
            ("Weighted", "Length", 82, 220, "center"),
            ("Length", "TPS", 192, 106, "left"),
            ("Cache", "Batch", 347, 204, "left"),
            ("Length", "Isolated", 362, 50, "right"),
            ("Pure", "Isolated", 256, 72, "right"),
        ],
        "zoom_labels": [
            ("Cache", "Cache", 171, 150, "left"),
            ("Balanced", "Cache", 178, 167, "left"),
            ("Pure", "Cache", 184, 182, "left"),
            ("User", "Cache", 197, 222, "center"),
            ("Cache", "Sticky", 232, 192, "left"),
        ],
    },
    "W2": {
        "stem": "w2-short-long-ttft-p90", "level": 41, "count": 36,
        "axes": ("P90 TTFT for short requests (s)", "P90 TTFT for long requests (s)"),
        "limits": (0.112, 84, 11, 465),
        "major": ((0.2, 1, 10, 50), (15, 30, 100, 300)),
        "minor": ((0.5, 2, 5, 20), (20, 50, 200)),
        "inset": (208, 158, 187, 79),
        "zoom": (0.132, 2.08, 14.10, 15.99),
        "zmajor": ((0.2, 0.5, 1, 2), (14.5, 15, 15.5)),
        "zminor": ((0.3,), ()),
        "caption": (177, 66),
        "labels": [
            ("Weighted", "Isolated", 81, 231, "left"),
            ("BinPack", "Isolated", 85, 209, "left"),
            ("Length", "Isolated", 128, 172, "right"),
            ("Cache", "Isolated", 85, 106, "left"),
            ("Weighted", "Length", 349, 126, "right"),
        ],
        "zoom_labels": [
            ("Length", "Dynamic", 228, 195, "left"),
            ("Length", "Cache", 255, 226, "left"),
            ("Length", "Length", 251, 212, "left"),
            ("Cache", "Dynamic", 342, 183, "right"),
            ("Cache", "Cache", 367, 166, "right"),
        ],
    },
}


def read_rows(path, workload, level):
    """Accept standard metrics.report CSVs and original wide pressure summaries."""
    selected = {}
    with path.open(encoding="utf-8-sig") as stream:
        for r in csv.DictReader(stream):
            pair = r.get("routing") or r["service"], r["engine"]
            flag = r.get("comparable") or r["ranked"]
            if (r.get("workload", workload).upper() != workload or int(r.get("level", level)) != level
                    or flag != str(comparable(workload, pair))):
                raise ValueError(f"Unexpected experiment or comparison flag for {pair}")
            if flag != "True":
                continue
            cells = selected.setdefault(r.get("scope", "pooled"), {})
            if pair in cells:
                raise ValueError(f"Duplicate {pair} in {path}")
            cells[pair] = r
    return selected


def load(workload, case, directory):
    rows = read_rows(directory / "summary.csv", workload, case["level"])
    pooled = rows["pooled"]
    # W1 includes all comparable points regardless of the separate KV capacity audit.
    if workload == "W1":
        points = {p: (float(r["ttft_p90_ms"]) / 1000, float(r["tpot_p90_ms"])) for p, r in pooled.items()}
    elif all("short_ttft_p90_ms" in r and "long_ttft_p90_ms" in r for r in pooled.values()):
        points = {p: (float(r["short_ttft_p90_ms"]) / 1000, float(r["long_ttft_p90_ms"]) / 1000)
                  for p, r in pooled.items()}
    else:
        if "short" not in rows or "long" not in rows:
            rows = read_rows(directory / "by_length.csv", workload, case["level"])
        if rows["short"].keys() != pooled.keys() or rows["long"].keys() != pooled.keys():
            raise ValueError("Unmatched short and long strategies")
        points = {p: (float(rows["short"][p]["ttft_p90_ms"]) / 1000,
                      float(rows["long"][p]["ttft_p90_ms"]) / 1000) for p in pooled}
    if not all(math.isfinite(v) and v > 0 for xy in points.values() for v in xy):
        raise ValueError("Expected positive, finite P90 values")
    if len(points) != case["count"]:
        raise ValueError(f"Expected {case['count']} comparable strategies, got {len(points)}")
    return points


def panel(fig, box, points, front, limits, major, minor, log_axes, *, detail=False):
    ax = fig.add_axes([v / PAGE[i % 2] for i, v in enumerate(box)])
    plot.panel(ax, points, front, "", "")
    for axis, name, ticks, marks in zip((ax.xaxis, ax.yaxis), "xy", major, minor):
        getattr(ax, f"set_{name}scale")("log" if name in log_axes else "linear")
        axis.set_major_locator(FixedLocator(ticks))
        axis.set_major_formatter(StrMethodFormatter("{x:g}"))
        axis.set_minor_locator(FixedLocator(marks))
        axis.set_minor_formatter(NullFormatter())
    ax.set(xlim=limits[:2], ylim=limits[2:])
    ax.tick_params(length=2.5, width=0.55, labelsize=8.6, pad=2.5)
    ax.tick_params(which="minor", length=1.7, width=0.4)
    # The grouped W2 inset uses slightly larger markers than its overview.
    groups = [is_front for is_front in (False, True)
              if any((key in front) == is_front for key in points)]
    for artist, is_front in zip(ax.collections, groups, strict=True):
        artist.set_facecolor(ORANGE if is_front else BLUE)
        artist.set_sizes([25 if is_front else (23.3 if detail else 20.8)])
        artist.set_zorder(4 if is_front else 3)
    return ax


def annotate(ax, labels, points, front):
    for routing, engine, x, y, align in labels:
        key = routing, engine
        color = ORANGE if key in front else INK
        anchor = {"left": (0, 0.5), "right": (1, 0.5), "center": (0.5, 0)}[align]
        ax.annotate(" × ".join(key), xy=points[key], xycoords="data",
                    xytext=(x, y), textcoords="figure points", ha=align, va="center",
                    fontsize=9.1, color=color, zorder=5,
                    arrowprops=dict(arrowstyle="-", relpos=anchor, lw=0.5, color=color,
                                    shrinkA=1, shrinkB=4.1))


def draw_capacity(directory):
    """Show all 88 cells, including strategies excluded from the latency frontier."""
    from simulator.policies.engine import LABELS as engines
    from simulator.policies.service import LABELS as routes

    with (directory / "summary.csv").open(encoding="utf-8") as stream:
        cells = {(r["routing"], r["engine"]): int(r["seeds_above_gpu"]) for r in csv.DictReader(stream)}
    series = [[cells[route, engine] for engine in engines.values()] for route in routes.values()]
    cmap = LinearSegmentedColormap.from_list("risk", ["#fff5e9", "#f2ab71", "#c1430a", "#862e0c"])
    cmap.set_under("#dcecf6")
    fig, ax = plt.subplots(figsize=(8.8, 3.95), dpi=144)
    fig.subplots_adjust(left=.109, right=.989, bottom=.145, top=.742)
    ax.imshow(series, vmin=.5, vmax=100, aspect="auto", cmap=cmap)
    ax.set_xticks(range(len(engines)), labels=list(engines.values()))
    ax.set_yticks(range(len(routes)), labels=list(routes.values()))
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=6, labelsize=10)
    ax.set_xticks([x + .5 for x in range(len(engines)-1)], minor=True)
    ax.set_yticks([y + .5 for y in range(len(routes)-1)], minor=True)
    ax.grid(which="minor", color="white", linewidth=1.4)
    ax.tick_params(which="minor", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for y, counts in enumerate(series):
        for x, number in enumerate(counts):
            color = BLUE if number == 0 else "white" if number >= 55 else INK
            ax.text(x, y, str(number), color=color, ha="center", va="center", fontsize=10.5)
    fig.text(.012, .92, "W1   /   GPU KV capacity exceeded", fontsize=15, weight="bold")
    fig.text(.012, .85, "Runs above 322,816 tokens on any engine, out of 100 per strategy",
             fontsize=11)
    fig.text(.012, .05, "Rows show service routing. Columns show engine scheduling. "
             "Blue cells stayed within capacity in every run.", fontsize=10)
    fig.text(.989, .92, "A100   /   80% prefix sampling", fontsize=11, color=BLUE, ha="right")
    fig.savefig(directory / "gpu-kv-over.pdf", metadata={"CreationDate": None})
    fig.savefig(directory / "gpu-kv-over.png", dpi=300)
    plt.close(fig)


def draw(workload, case, *, directory=None):
    if directory is None:
        directory = OUT / workload.lower()
    points = load(workload, case, directory)
    front = plot.pareto(points)
    x0, x1, y0, y1 = case["zoom"]
    detail = {p: (x, y) for p, (x, y) in points.items() if x0 <= x <= x1 and y0 <= y <= y1}
    xmin, xmax, ymin, ymax = case["limits"]
    if not all(xmin < x < xmax and ymin < y < ymax for x, y in points.values()):
        raise ValueError("Overview limits need adjustment")
    if not front <= detail.keys() or not front <= {(r, e) for r, e, *_ in case["zoom_labels"]}:
        raise ValueError("Not all Pareto strategies have inset labels")
    fig = plt.figure(figsize=(PAGE[0]/72, PAGE[1]/72), dpi=144)
    ax = panel(fig, MAIN, points, front, case["limits"], case["major"], case["minor"],
               "xy" if workload == "W2" else "x")
    ax.set_xlabel(case["axes"][0], fontsize=10.5, labelpad=4)
    ax.set_ylabel(case["axes"][1], fontsize=10.5, labelpad=6)
    ax.add_patch(Rectangle((x0, y0), x1-x0, y1-y0, fc="none", ec=BORDER, lw=0.5,
                           ls=(0, (4, 2.8)), zorder=2))
    fig.text(case["caption"][0]/PAGE[0], case["caption"][1]/PAGE[1],
             "Detail", ha="right", va="center", fontsize=8.4)
    inset = panel(fig, case["inset"], detail, front, case["zoom"], case["zmajor"],
                  case["zminor"], "x" if workload == "W2" else "", detail=True)
    inset.text(0.98, 0.96, "Detail", ha="right", va="top", fontsize=8.4, transform=inset.transAxes)
    annotate(ax, case["labels"], points, front)
    annotate(inset, case["zoom_labels"], detail, front)
    legend = [Line2D([], [], color=c, marker=m, linestyle="", markersize=5, label=l)
              for c, m, l in [(ORANGE, "D", "Pareto-optimal"), (BLUE, "o", "Other strategies")]]
    fig.legend(handles=legend, loc="upper center", ncol=2, frameon=False, handletextpad=0.2,
               fontsize=9.4, borderaxespad=0.08, bbox_to_anchor=(0.53, 1))
    # Ensure the inset and its tick labels never obscure overview measurements.
    fig.canvas.draw()
    inset_bounds = inset.get_tightbbox(fig.canvas.get_renderer()).padded(4 * fig.dpi/72)
    for key, xy in points.items():
        if inset_bounds.contains(*ax.transData.transform(xy)):
            raise ValueError(f"Inset would hide {key}")
    stem = directory / case["stem"]
    fig.savefig(stem.with_suffix(".pdf"), metadata={"CreationDate": None})
    # Match the published raster size. Agg truncates fractional pixels by default.
    fig.set_size_inches(*(round(side * 600 / 72) / 600 for side in PAGE))
    fig.savefig(stem.with_suffix(".png"), dpi=600)
    plt.close(fig)
    with (directory / "latency_p90.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["routing", "engine", *plot.LABELS[workload][2:], "pareto", "in_detail"])
        for pair, xy in points.items():
            writer.writerow([*pair, *xy, pair in front, pair in detail])
    print(f"{workload}: {len(points)} ranked strategies, {len(detail)} in detail.")
    for pair in sorted(front, key=points.get):
        print("  ", " × ".join(pair), *points[pair])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--single-window", action="store_true", help="Plot the continuous multi-prefill snapshot")
    group.add_argument("--w1-kv80", action="store_true", help="Plot continuous W1 at 80% prefix sampling")
    parser.add_argument("--workload", choices=("W1", "W2"))
    args = parser.parse_args()
    if args.w1_kv80 and args.workload == "W2":
        parser.error("--w1-kv80 is a W1 snapshot")
    if args.single_window or args.w1_kv80:
        OUT = OUT / "single-window"
        CASES["W1"].update(limits=(1.4, 3000, 24, 215), inset=(135, 146, 144, 91),
                           zoom=(1.78, 3.05, 35, 64), caption=(71, 38), zmajor=((2, 2.5, 3), (40, 50, 60)),
                           zoom_labels=[("Cache", "Cache", 166, 151, "left"),
                                        ("Balanced", "Cache", 176, 165, "left"),
                                        ("Pure", "Cache", 186, 178, "left"),
                                        ("User", "Cache", 190, 221, "center"),
                                        ("Cache", "Sticky", 213, 213, "left")],
                           labels=[("Weighted", "Length", 82, 220, "center"),
                                   ("Length", "TPS", 192, 103, "left"),
                                   ("Cache", "Batch", 338, 211, "left"),
                                   ("Length", "Isolated", 369, 49, "right"),
                                   ("Pure", "Isolated", 244, 67, "right")])
        CASES["W2"].update(limits=(0.112, 84, 12, 770),
                           zoom=(0.132, 3.25, 15.8, 19.5),
                           zmajor=((0.2, 0.5, 1, 2, 3), (16, 17, 18, 19)),
                           caption=(183, 62),
                           labels=[("Weighted", "Isolated", 82, 234, "left"),
                                   ("BinPack", "Isolated", 85, 203, "left"),
                                   ("Length", "Isolated", 132, 162, "right"),
                                   ("Cache", "Isolated", 84, 84, "left"),
                                   ("Weighted", "Length", 349, 135, "right")],
                           zoom_labels=[("Length", "Dynamic", 226, 184, "left"),
                                        ("Length", "Cache", 250, 228, "left"),
                                        ("Length", "Length", 252, 210, "left"),
                                        ("Cache", "Dynamic", 349, 170, "right"),
                                        ("Cache", "Cache", 366, 196, "right")])
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    family = next(f for f in ("Times New Roman", "Liberation Serif", "DejaVu Serif") if f in fonts)
    with plt.rc_context({"font.family": family, "font.size": 9, "axes.linewidth": 0.55,
                         "pdf.fonttype": 42, "axes.edgecolor": INK, "axes.labelcolor": INK,
                         "text.color": INK, "xtick.color": INK, "ytick.color": INK}):
        if args.w1_kv80:
            draw("W1", CASES["W1"], directory=OUT / "w1-kv80")
            draw_capacity(OUT / "w1-kv80")
        else:
            for workload, case in CASES.items():
                if args.workload is None or workload == args.workload:
                    draw(workload, case)

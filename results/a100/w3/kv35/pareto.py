"""Compare the two A100 W3 topologies, ranking each independently."""
import csv
from itertools import product
from math import floor, ceil, isfinite, log10
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import NullLocator, MaxNLocator

ROOT = Path(__file__).resolve().parent
LIMIT = 322_816
INK, BLUE, ORANGE, GREY = "#15191d", "#174d78", "#bf4109", "#636d75"
SPLITS = ((6, 6, BLUE, "o"), (7, 5, ORANGE, "^"))
P = ("PD", "Dynamic", "Fixed", "Length", "Cache", "Sticky", "Isolated", "Batch")
D = ("Length", "Cache", "Dynamic", "Fixed", "TPS", "Sticky", "Isolated", "Batch")


def load():
    groups = {(p, d): {} for p, d, _, _ in SPLITS}
    with (ROOT / "summary.csv").open(encoding="utf-8-sig", newline="") as src:
        for r in csv.DictReader(src):
            split = int(r["np"]), int(r["nd"])
            key = r["P"], r["D"]
            if split not in groups or key in groups[split]:
                raise ValueError(f"Unexpected or duplicate cell: {split}, {key}")
            config = tuple(float(r[k]) for k in ("samples", "routing_seeds", "seeds",
                                                  "rate", "sample_fraction", "n", "n_d"))
            if config != (10, 10, 100, 1, .35, 944, 938):
                raise ValueError(f"Unexpected sampling configuration: {config}")
            groups[split][key] = r
    return [rank(groups[p, d]) for p, d, _, _ in SPLITS]


def rank(rows):
    if set(rows) != set(product(P, D)):
        raise ValueError("Expected the full 8 × 8 policy matrix")
    xy, over = {}, {}
    for k, r in rows.items():
        xy[k] = float(r["ttft90"]), float(r["p99_ms"])
        if not all(t > 0 and isfinite(t) for t in xy[k]):
            raise ValueError(f"Invalid latency for {k}")
        over[k], peak = int(r["kv_over"]), float(r["kv_max"])
        if not (0 <= over[k] <= 100 and isfinite(peak) and peak >= 0
                and bool(over[k]) == (peak > LIMIT)):
            raise ValueError(f"Inconsistent KV statistics for {k}")
    feasible = {k: v for k, v in xy.items() if not over[k]}
    front = {k for k, (x, y) in feasible.items()
             if not any(u <= x and v <= y and (u < x or v < y)
                        for u, v in feasible.values())}
    return xy, over, front


def axes_style(ax, title):
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(title, fontsize=10.5, pad=7)
    ax.tick_params(length=3, pad=3, width=.55)
    ax.set_xlabel("P90 TTFT (s)", fontsize=10.5, labelpad=5)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_minor_locator(NullLocator())


def log_bounds(ax, values, horizontal):
    low, high = min(values) / (1.9 if horizontal else 1.35), max(values) * 1.55
    ticks = [m * 10**p for p in range(floor(log10(low)), ceil(log10(high)) + 1)
             for m in (1, 3) if low <= m * 10**p <= high]
    (ax.set_xlim if horizontal else ax.set_ylim)(low, high)
    (ax.set_xticks if horizontal else ax.set_yticks)(ticks, labels=[f"{v:,g}" for v in ticks])


def plot_points(ax, dataset, color, shape, zoom):
    xy, over, front = dataset
    for which, marker, size, z in (("normal", shape, 19, 3), ("over", "x", 26, 4), ("front", "D", 32, 5)):
        locations = sorted({v for k, v in xy.items() if
                            ("over" if over[k] else "front" if k in front else "normal") == which})
        if not locations:
            continue
        if which == "front" and zoom:
            ax.plot(*zip(*locations), color=color, lw=.75, alpha=.8, zorder=2)
        kwargs = dict(color=color, linewidths=1) if marker == "x" else dict(
            facecolors=color, edgecolors="white", linewidths=.55)
        ax.scatter(*zip(*locations), s=size if zoom else size * .68, marker=marker,
                   zorder=z, **kwargs)


def annotate(ax, locations, anchor, label):
    # A single label links both topology-specific coordinates without shifting either point.
    for point in sorted(set(locations)):
        ax.annotate(label, xy=point, xytext=anchor, textcoords="axes fraction", ha="center",
                    va="center", fontsize=8.1, zorder=2, color="none",
                    arrowprops=dict(arrowstyle="-", lw=.58, color=GREY, shrinkA=1.5, shrinkB=4))
    ax.text(*anchor, label, transform=ax.transAxes, fontsize=8.1, color=INK, va="center",
            ha="center", zorder=6, bbox=dict(facecolor="white", edgecolor="none", pad=.4))


def main():
    series = load()
    with (ROOT / "pareto.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["np", "nd", "prefill", "decode", "ttft_p90_s", "tpot_p99_ms_per_token",
                    "kv_over", "pareto"])
        for (p, d, _, _), (pts, over, front) in zip(SPLITS, series):
            for k in product(P, D):
                w.writerow([p, d, *k, *pts[k], over[k], int(k in front)])
            print(f"{p}P + {d}D", sorted(front), "KV flagged", sum(bool(v) for v in over.values()))
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next(f for f in ("Times New Roman", "Liberation Serif", "DejaVu Serif") if f in fonts)
    plt.rcParams.update({"font.family": font, "font.size": 9, "axes.linewidth": .7,
                         "axes.edgecolor": INK, "text.color": INK, "axes.labelcolor": INK,
                         "pdf.fonttype": 42, "xtick.color": INK, "ytick.color": INK})
    fig = plt.figure(figsize=(7, 3.88))
    a, b = [fig.add_axes(box) for box in ((.102, .235, .325, .585), (.523, .235, .455, .585))]
    all_xy = [pt for xy, _, _ in series for pt in xy.values()]
    a.set(xscale="log", yscale="log")
    for j in (0, 1):
        log_bounds(a, [v[j] for v in all_xy], j == 0)
    axes_style(a, "(a)  All 64 pairs per split")
    axes_style(b, "(b)  Low-latency region")
    a.set_ylabel("P99 TPOT (ms/token)", fontsize=10.5, labelpad=5)
    # Show the whole low-latency cluster in the linear detail, including over-budget points.
    detail = {(x, y) for x, y in all_xy if x <= 10 and y <= 100}
    detail.update(xy["Cache", "Cache"] for xy, _, _ in series)
    x0 = max(min(x for x, y in detail) * .62, min(x for x, y in detail) - .5)
    x1 = max(x for x, y in detail) + .5
    y0 = min(y for x, y in detail) - 3
    y1 = max(y for x, y in detail) + 3
    b.set(xlim=(x0, x1), ylim=(y0, y1))
    b.xaxis.set_major_locator(MaxNLocator(7))
    b.yaxis.set_major_locator(MaxNLocator(6))
    a.add_patch(Rectangle((x0, y0), x1-x0, y1-y0, lw=.7, ls=(0, (3, 3)), ec=GREY, fc="none"))
    annotate(a, [(x1, y1)], (.49, .29), "Detail (b)")
    for (p, d, color, marker), data in zip(SPLITS, series):
        plot_points(a, data, color, marker, False)
        plot_points(b, data, color, marker, True)
    for key, pos in [(("Cache", "Cache"), (.15, .24)),
                     (("PD", "Cache"), (.36, .22))]:
        pts = [xy[key] for xy, _, _ in series if xy[key] in detail]
        if pts:
            annotate(b, pts, pos, " × ".join(key))
    annotate(b, [series[1][0]["Batch", "Cache"]], (.567, .277), "Batch × Cache")
    for key, pos in [(("Cache", "Batch"), (.26, .9)), (("Isolated", "Isolated"), (.29, .62))]:
        annotate(a, [xy[key] for xy, _, _ in series], pos, "D = " + key[1])
    handles = [Line2D([], [], ls="", marker=marker, markersize=5.4, color=c, label=lab)
               for marker, c, lab in [("o", BLUE, "6P + 6D"), ("^", ORANGE, "7P + 5D"),
                                      ("D", INK, "Pareto-optimal within split"),
                                      ("x", INK, "GPU KV limit exceeded")]]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.51, .998), ncol=4,
               fontsize=9.5, frameon=False, columnspacing=1.7, handlelength=1, handletextpad=.35)
    fig.text(.51, .035, "W3   ·   Qwen-Plus B   ·   A100 TP8   ·   35% prefix-aware sampling   ·   "
             "10 samples × 10 routing seeds", ha="center", fontsize=8.7, color=GREY)
    fig.savefig(ROOT / "pareto.png", dpi=600)
    fig.savefig(ROOT / "pareto.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()

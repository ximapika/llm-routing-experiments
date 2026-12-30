"""W3 5P + 3D, prefix-aware 36% sampling. Recompute the frontier at full precision."""
import csv
from itertools import product
from math import ceil, floor, isfinite, log10
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import NullLocator, MaxNLocator

ROOT = Path(__file__).resolve().parent
LIMIT = 322_816
INK, BLUE, ORANGE, GREY = "#15191d", "#174d78", "#bf4109", "#65747d"
P = ("PD", "Dynamic", "Fixed", "Length", "Cache", "Sticky", "Isolated", "Batch")
D = ("Length", "Cache", "Dynamic", "Fixed", "TPS", "Sticky", "Isolated", "Batch")


def load(path):
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as src:
        for r in csv.DictReader(src):
            k = r["P"], r["D"]
            if k in rows:
                raise ValueError(f"Duplicate cell {k}")
            config = tuple(float(r[f]) for f in ("np", "nd", "pct", "sample_fraction", "rate",
                                                  "samples", "routing_seeds", "seeds", "n"))
            if config != (5, 3, 36, .36, 1, 10, 10, 100, 971) or not 0 < float(r["n_d"]) <= 971:
                raise ValueError(f"Unexpected replay settings for {k}")
            if float(r.get("limit", LIMIT)) != LIMIT:
                raise ValueError(f"Unexpected KV limit for {k}")
            rows[k] = r
    if len({float(r["n_d"]) for r in rows.values()}) != 1:
        raise ValueError("Inconsistent Decode cohort")
    return rank(rows)


def rank(rows):
    if set(rows) != set(product(P, D)):
        raise ValueError("Expected the full 8 × 8 policy matrix")
    xy, over = {}, {}
    for key, r in rows.items():
        xy[key] = float(r["ttft90"]), float(r["p99_ms"])
        if not all(t > 0 and isfinite(t) for t in xy[key]):
            raise ValueError(f"Invalid latency for {key}")
        n, peak = float(r["kv_over"]), float(r["kv_max"])
        if not (n.is_integer() and 0 <= n <= 100 and isfinite(peak) and peak >= 0
                and (n > 0) == (peak > LIMIT)):
            raise ValueError(f"Inconsistent KV statistics for {key}")
        over[key] = int(n)
    valid = {k: v for k, v in xy.items() if not over[k]}
    front = {k for k, (x, y) in valid.items()
             if not any(u <= x and v <= y and (u < x or v < y) for u, v in valid.values())}
    return xy, over, front


def log_bounds(ax, values, horizontal):
    low, high = min(values) / (1.85 if horizontal else 1.55), max(values) * 1.65
    ticks = [m * 10**p for p in range(floor(log10(low)), ceil(log10(high)) + 1)
             for m in (1, 3) if low <= m * 10**p <= high]
    (ax.set_xlim if horizontal else ax.set_ylim)(low, high)
    (ax.set_xticks if horizontal else ax.set_yticks)(ticks, labels=[f"{v:,g}" for v in ticks])


def points(ax, data, detail):
    xy, over, front = data
    # Large grey crosses extend beyond nearby or coincident eligible markers.
    for group, marker, color, size, z in (("over", "x", GREY, 44, 3),
                                          ("other", "o", BLUE, 19, 4),
                                          ("front", "D", ORANGE, 30, 5)):
        pts = sorted({pt for k, pt in xy.items() if
                      ("over" if over[k] else "front" if k in front else "other") == group})
        if not pts:
            continue
        if group == "front" and detail:
            ax.plot(*zip(*pts), color=ORANGE, lw=.75, zorder=2)
        style = dict(color=color, linewidths=1.05) if marker == "x" else dict(
            facecolors=color, edgecolors="white", linewidths=.55)
        ax.scatter(*zip(*pts), s=size if detail else .65*size, marker=marker, zorder=z, **style)


def label(ax, point, anchor, text, color=INK):
    ax.annotate(text, xy=point, xytext=anchor, textcoords="axes fraction",
                ha="center", va="center", fontsize=8.3, color=color,
                arrowprops=dict(arrowstyle="-", lw=.66, color=color, shrinkA=1.3, shrinkB=5),
                zorder=2)


def main():
    xy, over, front = data = load(ROOT / "summary.csv")
    with (ROOT / "pareto.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["np", "nd", "prefill", "decode", "ttft_p90_s", "tpot_p99_ms_per_token",
                    "kv_over", "pareto"])
        for k in product(P, D):
            w.writerow([5, 3, *k, *xy[k], over[k], int(k in front)])
    print("Pareto", sorted(front), "KV flagged", sum(bool(n) for n in over.values()))
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next(f for f in ("Times New Roman", "Liberation Serif", "DejaVu Serif") if f in fonts)
    plt.rcParams.update({"font.family": font, "font.size": 9, "axes.linewidth": .7,
                         "axes.edgecolor": INK, "text.color": INK, "axes.labelcolor": INK,
                         "pdf.fonttype": 42, "xtick.color": INK, "ytick.color": INK})
    fig = plt.figure(figsize=(7.35, 3.95))
    a, b = [fig.add_axes(box) for box in ((.102, .235, .323, .585), (.521, .235, .455, .585))]
    a.set(xscale="log", yscale="log")
    for j in (0, 1):
        log_bounds(a, [v[j] for v in xy.values()], j == 0)
    for ax, title in ((a, "(a)  All 64 policy pairs"), (b, "(b)  Low-latency region")):
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(title, fontsize=10.6, pad=7)
        ax.tick_params(length=3, pad=3, width=.55)
        ax.set_xlabel("P90 TTFT (s)", fontsize=10.5, labelpad=5)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_minor_locator(NullLocator())
    a.set_ylabel("P99 TPOT (ms/token)", fontsize=10.5, labelpad=5)
    # The detail includes all the low-latency points, including KV violations.
    detail = {pt for pt in xy.values() if pt[0] <= 10 and pt[1] <= 100}
    detail.update(xy[k] for k in front | {("Cache", "Cache"), ("Cache", "Dynamic"), ("PD", "Dynamic")})
    x0 = max(.1, min(x for x, y in detail) - .55)
    x1 = max(x for x, y in detail) + .55
    y0 = max(.1, min(y for x, y in detail) - 9)
    y1 = max(y for x, y in detail) + 5
    b.set(xlim=(x0, x1), ylim=(y0, y1))
    b.xaxis.set_major_locator(MaxNLocator(7))
    b.yaxis.set_major_locator(MaxNLocator(6))
    a.add_patch(Rectangle((x0, y0), x1-x0, y1-y0, lw=.7, ls=(0, (3, 3)), ec=GREY, fc="none"))
    label(a, (x1, y1), (.496, .355), "Detail (b)")
    points(a, data, False)
    points(b, data, True)
    # At paper scale the Dynamic and Length points can be sub-pixel neighbors.
    # Use separate labels and exact coordinates. Color encodes eligibility and rank.
    for key, pos in [(("Cache", "Cache"), (.26, .930)),
                     (("Cache", "Dynamic"), (.163, .072)),
                     (("Cache", "Length"), (.163, (63 - y0)/(y1 - y0))),
                     (("PD", "Dynamic"), (.503, .072)),
                     (("PD", "Length"), (.503, (63 - y0)/(y1 - y0)))]:
        color = ORANGE if key in front else GREY if over[key] else BLUE
        title = " × ".join(key) + ("†" if over[key] else "")
        label(b, xy[key], pos, title, color)
    for key, pos in [(("Cache", "Batch"), (.245, .915)), (("Isolated", "Isolated"), (.25, .675))]:
        label(a, xy[key], pos, "D = " + key[1])
    handles = [Line2D([], [], ls="", marker=marker, markersize=5.5, color=c, label=lab)
               for marker, c, lab in [("D", ORANGE, "Pareto-optimal"), ("o", BLUE, "Other eligible pairs"),
                                      ("x", GREY, "GPU KV limit exceeded (†)")]]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.51, .998), ncol=3,
               fontsize=9.6, frameon=False, columnspacing=2.2, handlelength=1, handletextpad=.35)
    fig.text(.51, .036, "W3   ·   Qwen-Plus B   ·   5P + 3D   ·   A100 TP8   ·   36% prefix-aware sampling   ·   "
             "10 samples × 10 routing seeds", ha="center", fontsize=8.55, color=GREY)
    fig.savefig(ROOT / "pareto.png", dpi=600)
    fig.savefig(ROOT / "pareto.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()

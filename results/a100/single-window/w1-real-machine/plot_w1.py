"""Draw the SIGCOMM figures from the measured W1 policy matrix.

Run with Python 3.10+ and Matplotlib. By default the 56 measurements come from
summary.csv. A portable copy of the plotted values is saved too.
"""
import argparse
import csv
from itertools import product
from math import isfinite
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, NullFormatter, StrMethodFormatter

ROOT = Path(__file__).resolve().parent
ROUTES = "Weighted Cache Length BinPack Pure Balanced User".split()
ENGINES = "Fixed Dynamic Cache Length Batch Isolated Sticky TPS".split()
BEST = ("Cache", "Cache")
INK, BLUE, ORANGE, RULE = "#10171d", "#174d78", "#b33d0b", "#738592"
WIDTH = 503.28  # 2 x 3.33" columns + 0.33" gutter, in PDF points
ZOOM = (1.81, 2.87, 27, 55)
FONT = next(f for f in ("Times New Roman", "Liberation Serif", "DejaVu Serif")
            if f in {face.name for face in font_manager.fontManager.ttflist})
mpl.rcParams.update({
    "font.family": FONT, "font.size": 10.2, "text.color": INK,
    "axes.linewidth": .7, "axes.labelcolor": INK, "axes.edgecolor": INK,
    "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42,
    "pdf.use14corefonts": False, "savefig.facecolor": "white",
})


def read(source):
    points = {}
    with source.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            pair = row["routing"], row["engine"]
            if pair in points:
                raise ValueError(f"Duplicate {pair}")
            if [int(row[k]) for k in ("sample", "seed", "dram_gib", "requests", "tpot_samples")] != [5, 7, 512, 3137, 3132]:
                raise ValueError(f"Unexpected W1 cohort for {pair}")
            # Use only real measurements, converting the first coordinate to seconds.
            points[pair] = float(row["ttft_p90_ms"]) / 1000, float(row["tpot_p90_ms"])
    if set(points) != set(product(ROUTES, ENGINES)):
        raise ValueError("Expected exactly the 7 × 8 W1 combinations")
    if not all(isfinite(v) and v > 0 for p in points.values() for v in p):
        raise ValueError("Expected finite positive latencies")
    for n in (0, 1):
        minimum = min(p[n] for p in points.values())
        if [k for k, p in points.items() if p[n] == minimum] != [BEST]:
            raise ValueError("The data no longer have Cache × Cache as the unique joint winner")
    return points


def inside(xy, lim):
    x, y = xy
    return lim[0] < x < lim[1] and lim[2] < y < lim[3]


def export(fig, name, title):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    labels = [a for a in fig.findobj(mpl.text.Text)
              if a.get_visible() and a.get_text() and a.get_fontsize() >= 10]
    boxes = [mpl.text.Text.get_window_extent(a, r) for a in labels]
    for i, b in enumerate(boxes):
        if not fig.bbox.contains(*b.p0) or not fig.bbox.contains(*b.p1):
            raise ValueError(f"Out of bounds: {labels[i].get_text()}")
        for j in range(i):
            if b.overlaps(boxes[j]):
                raise ValueError(f"Collision: {labels[i].get_text()} and {labels[j].get_text()}")
    fig.savefig(ROOT / (name + ".pdf"), metadata={"Title": title, "CreationDate": None})
    fig.savefig(ROOT / (name + ".png"), dpi=600)
    print(f"{name}: {len(labels)} labels, {FONT}")
    plt.close(fig)


def foreground(bg):
    def linear(c):
        return c / 12.92 if c <= .04045 else ((c + .055) / 1.055) ** 2.4
    luminance = sum(w * linear(v) for w, v in zip((.2126, .7152, .0722), to_rgb(bg)))
    return "white" if 1.05 / (luminance + .05) >= 4.5 else "black"


def matrix(points):
    height, left, rh = 350, 62, 16
    cw = (WIDTH - left - 2) / len(ENGINES)
    fig = plt.figure(figsize=(WIDTH/72, height/72), dpi=144)
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, WIDTH), ylim=(height, 0))
    ax.set_axis_off()

    def text(x, y, s, size=10.2, bold=False, align="center", color=INK):
        ax.text(x, y, s, ha=align, va="center", color=color, fontsize=size,
                weight="bold" if bold else "normal")

    def rect(x, y, w, h, color, edge="none", lw=0):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=color, edgecolor=edge, lw=lw))

    def framed(x, y, w, h):
        rect(x, y, w, h, ORANGE)
        rect(x+1.45, y+1.45, w-2.9, h-2.9, "none", "white", .65)

    # Both palettes get lighter with increasing latency. The TTFT ramp separates
    # the many values between 2 and 10 seconds without clipping the long tail.
    scales = [
        ("(a)  P90 TTFT (s)", "Log scale", LogNorm(2, 2000), [2, 5, 10, 50, 200, 500, 2000],
         [(0, "#0b3458"), (.105, "#29628d"), (.245, "#80b2cf"),
          (.55, "#b3d6e6"), (1, "#f3f7fa")]),
        ("(b)  P90 TPOT (ms/token)", "Linear scale", Normalize(30, 180), range(30, 181, 30),
         [(0, "#0b3458"), (.22, "#326f9c"), (.46, "#84b4ce"),
          (.72, "#c0ddea"), (1, "#f3f7fa")]),
    ]
    for k, (title, legend, norm, ticks, stops) in enumerate(scales):
        top = 1.5 + 169*k
        text(2, top+9.5, title, 12.5, True, "left")
        cmap = LinearSegmentedColormap.from_list("latency", stops)
        bx, bw = 245, 243
        text(bx-14, top+8, legend, 10.2, False, "right")
        for j in range(256):  # vector colorbar, no bitmap in the PDF
            rect(bx+j*bw/256, top+1, bw/256+.18, 5, cmap(j/255))
        for tick in ticks:
            xt = bx+bw*norm(tick)
            rect(xt-.25, top+6, .5, 2, INK)
            text(xt, top+13.7, f"{tick:g}")
        xc = (left+WIDTH-2)/2
        text(xc, top+24.7, "Request layer", 10.7, True)
        for start, stop in [(left, xc-38), (xc+38, WIDTH-2)]:
            rect(start, top+24.5, stop-start, .48, RULE)
        text(left-5, top+38.2, "Traffic layer", 10.2, True, "right")
        for j, engine in enumerate(ENGINES):
            x = left + j*cw
            text(x+cw/2, top+38.2, engine, bold=engine == BEST[1])
            for i, route in enumerate(ROUTES):
                y = top+46+i*rh
                if j == 0:
                    text(left-5, y+rh/2, route, 10.2, route == BEST[0], "right")
                v = points[route, engine][k]
                if not norm.vmin <= v <= norm.vmax:
                    raise ValueError(f"Color scale clips {v}")
                win = (route, engine) == BEST
                cell = x+.35, y+.35, cw-.7, rh-.7
                if win:
                    framed(*cell)
                    color = "white"
                else:
                    bg = cmap(norm(v))
                    rect(*cell, bg)
                    color = foreground(bg)
                text(x+cw/2, y+rh/2, f"{v:,.3f}" if k == 0 else f"{v:.2f}",
                     10.2, win, color=color)
    framed(2, 334, 19, 12)
    text(26, 340, "Cache × Cache minimizes both metrics", 10.5, True, "left")
    text(WIDTH-2, 340, "Darker blue indicates lower latency.", 10.2, False, "right")
    export(fig, "w1-p90-matrix", "W1 measured latency by traffic layer and request layer")


def scatter(points):
    height = 266
    fig = plt.figure(figsize=(WIDTH/72, height/72), dpi=144)
    detail = {p: xy for p, xy in points.items() if inside(xy, ZOOM)}
    front = {p for p, (x, y) in points.items()
             if not any(u <= x and v <= y and (u < x or v < y) for u, v in points.values())}
    if front != {BEST} or len(detail) != 5:
        raise ValueError("Check scatter labels against the data")

    def panel(box, data, limits, ticks, zoom=False):
        x, y, w, h = box
        ax = fig.add_axes([x/WIDTH, y/height, w/WIDTH, h/height])
        if not all(inside(pt, limits) for pt in data.values()):
            raise ValueError("A point lies outside the plot")
        if not zoom:
            ax.set_xscale("log")
        ax.set(xlim=limits[:2], ylim=limits[2:])
        for axis, major in zip((ax.xaxis, ax.yaxis), ticks):
            axis.set_major_locator(FixedLocator(major))
            axis.set_major_formatter(StrMethodFormatter("{x:g}"))
            axis.set_minor_locator(FixedLocator([]))
            axis.set_minor_formatter(NullFormatter())
        if not zoom:
            ax.xaxis.set_minor_locator(FixedLocator([5, 20, 50, 200, 500, 2000]))
        ax.tick_params(length=2.8, width=.6, pad=2.5)
        ax.tick_params(which="minor", length=1.8, width=.5)
        ax.spines[["top", "right"]].set_visible(False)
        for winner, c, marker in [(False, BLUE, "o"), (True, ORANGE, "D")]:
            xy = [v for p, v in data.items() if (p in front) == winner]
            ax.scatter(*zip(*xy), s=34 if winner else (30 if zoom else 25), marker=marker,
                       c=c, edgecolors="white", linewidth=.6, zorder=4 if winner else 3)
        return ax

    def label(ax, key, x, y, align):
        c = ORANGE if key == BEST else INK
        anchor = dict(left=(0, .5), right=(1, .5), center=(.5, 0))[align]
        ax.annotate(" × ".join(key), points[key], xytext=(x, y), textcoords="figure points",
                    color=c, ha=align, va="center", fontsize=10.2,
                    weight="bold" if key == BEST else "normal", zorder=5,
                    arrowprops=dict(arrowstyle="-", color=c, lw=.55, relpos=anchor,
                                    shrinkA=1, shrinkB=4.5))

    ax = panel((46, 34, 444, 208), points, (1.4, 2760, 17, 191),
               ([2, 10, 100, 1000], [40, 80, 120, 160]))
    ax.set_xlabel("P90 TTFT (s)", labelpad=4, fontsize=11.5)
    ax.set_ylabel("P90 TPOT (ms/token)", labelpad=5, fontsize=11.5)
    x0, x1, y0, y1 = ZOOM
    ax.add_patch(Rectangle((x0, y0), x1-x0, y1-y0, fc="none", ec=RULE, lw=.65,
                           ls=(0, (3.4, 2.5)), zorder=2))
    fig.text(74/WIDTH, 40/height, "Detail", ha="center", va="center")
    inset = panel((173, 139, 149, 103), detail, ZOOM, ([2, 2.4, 2.8], [30, 40, 50]), True)
    inset.text(.98, .96, "Detail", ha="right", va="top", transform=inset.transAxes)
    for item in [
        (("Weighted", "Length"), 101, 225, "center"),
        (("Length", "TPS"), 207, 105, "left"),
        (("BinPack", "Batch"), 377, 235, "left"),
        (("Cache", "Batch"), 414, 187, "left"),
        (("Balanced", "Isolated"), 323, 62, "right"),
        (("Length", "Isolated"), 475, 58, "right"),
    ]:
        label(ax, *item)
    for item in [
        (BEST, 216, 151, "left"),
        (("Pure", "Cache"), 211, 219, "center"),
        (("Balanced", "Cache"), 251, 173, "center"),
        (("User", "Cache"), 251, 234, "center"),
        (("Cache", "Sticky"), 320, 204, "right"),
    ]:
        label(inset, *item)
    handles = [Line2D([], [], color=c, marker=m, linestyle="", markersize=5.4, label=s)
               for c, m, s in [(ORANGE, "D", "Pareto-optimal"), (BLUE, "o", "Other strategies")]]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, handletextpad=.2,
               fontsize=10.7, borderaxespad=.1, bbox_to_anchor=(.53, 1.003))
    fig.canvas.draw()
    bounds = inset.get_tightbbox(fig.canvas.get_renderer()).padded(4*fig.dpi/72)
    for key, xy in points.items():
        if bounds.contains(*ax.transData.transform(xy)):
            raise ValueError(f"Detail panel hides {key}")
    for panel_ax, data in [(ax, points), (inset, detail)]:
        for a in panel_ax.texts:
            box = mpl.text.Text.get_window_extent(a, fig.canvas.get_renderer()).padded(3.7*fig.dpi/72)
            for key, xy in data.items():
                if box.contains(*panel_ax.transData.transform(xy)):
                    raise ValueError(f"{a.get_text()} hides {key}")
    export(fig, "w1-ttft-tpot-p90", "W1 measured latency across 56 policy pairs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path, nargs="?", default=ROOT/"summary.csv")
    data = read(parser.parse_args().summary)
    matrix(data)
    scatter(data)
    with (ROOT/"latency_p90.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["routing", "engine", "ttft_p90_s", "tpot_p90_ms_per_token", "pareto", "in_detail"])
        for key in product(ROUTES, ENGINES):
            writer.writerow([*key, *data[key], key == BEST, inside(data[key], ZOOM)])

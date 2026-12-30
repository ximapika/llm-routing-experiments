"""Validate the W3 Qwen-Plus B replays and render the publication matrices."""
import csv
import math
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import fmean

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
P = ("PD", "Dynamic", "Fixed", "Length", "Cache", "Sticky", "Isolated", "Batch")
D = ("Length", "Cache", "Dynamic", "Fixed", "TPS", "Sticky", "Isolated", "Batch")
LIMIT = 322_816
RATE = 35
LATENCY = ("ttft90", "p99_ms")
REUSE = ("p_hit", "d_hit")
TITLES = {"ttft90": "P90 TTFT (s)", "p99_ms": "P99 TPOT (ms/token)",
          "p_hit": "Prefill KV token reuse (%)", "d_hit": "Decode KV token reuse (%)"}
INK, ORANGE, GRAY, RULE = "#15191d", "#bf4109", "#394957", "#8c9ba5"
BLUES = LinearSegmentedColormap.from_list(
    "latency", ["#103e66", "#316b94", "#78a7c8", "#bbd7e9", "#eff6fa"])
FONTS = {f.name for f in font_manager.fontManager.ttflist}
FONT = next(f for f in ("Times New Roman", "Liberation Serif", "DejaVu Serif") if f in FONTS)
plt.rcParams.update({"font.family": FONT, "pdf.fonttype": 42, "ps.fonttype": 42,
                     "text.color": INK, "savefig.facecolor": "white"})


def read(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def measurements():
    # Recompute seed means and peak violations from the raw rows before plotting.
    runs = defaultdict(list)
    for r in read("runs.csv"):
        assert (r["trace"], float(r["pct"]), int(r["np"]), int(r["nd"])) == ("plusB", RATE, 7, 5)
        assert int(r["limit"]) == LIMIT and int(r["reuse"]) == 1
        assert (int(r["n"]), int(r["n_d"])) == (2696, 2678)
        runs[r["P"], r["D"]].append(r)
    rows = read("summary.csv")
    cells = {(r["P"], r["D"]): r for r in rows}
    assert len(rows) == 64 and cells.keys() == runs.keys() == set(product(P, D))
    flags = set()
    values = {m: {} for m in TITLES}
    for k, r in cells.items():
        assert int(r["seeds"]) == 10 and r["trace"] == "plusB" and float(r["pct"]) == RATE
        assert sorted(int(t["seed"]) for t in runs[k]) == list(range(7, 98, 10))
        for m in TITLES:
            v = fmean(float(t[m]) for t in runs[k])
            assert math.isclose(v, float(r[m]), rel_tol=1e-12)
            assert (0 <= v <= 1) if m in REUSE else (math.isfinite(v) and v > 0)
            values[m][k] = float(r[m]) * (100 if m in REUSE else 1)
        count = sum(max(float(t["p_peak"]), float(t["d_peak"])) > LIMIT for t in runs[k])
        assert count == int(r["kv_over"])
        if count:
            flags.add(k)
    return values, flags


def color_range(metric, values):
    # Saturate the latency scale, retaining all numeric labels including the long tail.
    if metric == 'ttft90':
        return Normalize(min(1, math.floor(min(values))), 7, clip=True)
    if metric == 'p99_ms':
        return Normalize(min(38, math.floor(min(values))), 66, clip=True)
    return Normalize(50, 90)


# Dimensions in points at a two-column width of seven inches.
W, X0, CW, RH, RIGHT = 504, 64, 54, 18, 496
PANEL_H = 60 + 8 * RH


def text(ax, x, y, s, size=9, *, align="center", color=INK, bold=False):
    return ax.text(x, y, s, ha=align, va="center", fontsize=size, color=color,
                   fontweight="bold" if bold else "normal")


def line(ax, x0, x1, y):
    ax.plot([x0, x1], [y, y], color=RULE, lw=.45, solid_capstyle="butt")


def swatch(ax, x, y, w, h, color):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=color, linewidth=0))


def scale(ax, top, norm, cmap, reuse):
    x0, width = 282, 201
    ax.imshow([list(range(256))], cmap=cmap, aspect="auto", interpolation="bilinear",
              extent=(x0, x0 + width, top + 6, top), zorder=0)
    for i in range(5):
        x = x0 + width * i / 4
        tick = norm.inverse(i / 4)
        label = ("≥" if i == 4 and not reuse else "") + f"{tick:g}"
        ax.plot([x, x], [top + 6, top + 8], color=GRAY, lw=.45)
        text(ax, x, top + 13, label, 8, color=GRAY)


def panel(ax, top, metric, values, flags, norm, prefix):
    reuse = metric in REUSE
    cmap = BLUES.reversed() if reuse else BLUES
    text(ax, 8, top + 10, prefix + TITLES[metric], 13, bold=True, align="left")
    scale(ax, top + 1, norm, cmap, reuse)
    mid = (X0 + RIGHT) / 2
    text(ax, mid, top + 30, "Decode policy", 10, bold=True)
    line(ax, X0, mid - 38, top + 30)
    line(ax, mid + 38, RIGHT, top + 30)
    text(ax, X0 - 7, top + 48, "Prefill", 9.6, bold=True, align="right")
    feasible = {k: v for k, v in values.items() if k not in flags}
    best = (max if reuse else min)(feasible.values(), default=None)
    for j, d in enumerate(D):
        x = X0 + j * CW
        text(ax, x + CW / 2, top + 48, d, 9.2)
        for i, p in enumerate(P):
            y = top + 60 + i * RH
            if j == 0:
                text(ax, X0 - 7, y + RH / 2, p, 9.2, align="right")
            v = values[p, d]
            winner = (p, d) in feasible and v == best
            bg = cmap(norm(v))
            lum = sum(w * ((c + .055) / 1.055) ** 2.4
                      for w, c in zip((.2126, .7152, .0722), bg[:3]))
            fg = "white" if lum < .19 else INK
            if winner:
                bg, fg = ORANGE, "white"
            swatch(ax, x + .35, y + .35, CW - .7, RH - .7, bg)
            places = 3 if metric == "ttft90" and v < 100 else 2 if v < 1000 else 1
            label = f"{v:,.{places}f}" + ("†" if (p, d) in flags else "")
            text(ax, x + CW / 2, y + RH / 2, label, 9.3, color=fg, bold=winner)


def render(name, metrics, values, flags):
    reuse = metrics[0] in REUSE
    height = 10 + len(metrics) * PANEL_H + (len(metrics) - 1) * 23 + 48
    fig = plt.figure(figsize=(W / 72, height / 72))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, W), ylim=(height, 0))
    ax.set_axis_off()
    for i, m in enumerate(metrics):
        prefix = ("(a)  ", "(b)  ")[i] if len(metrics) == 2 else ""
        norm = color_range(m, values[m].values())
        assert min(values[m].values())>=norm.vmin and (not reuse or max(values[m].values())<=norm.vmax)
        panel(ax, 10 + i * (PANEL_H + 23), m, values[m], flags, norm, prefix)
    y = height - 34
    if len(flags) < 64:
        swatch(ax, 9, y - 3.6, 10, 7.2, ORANGE)
        label = ("Maximum" if reuse else "Minimum") + " within the KV budget"
        text(ax, 23, y, label, 8.6, bold=True, align="left")
    if flags:
        text(ax, RIGHT, y, "†  Peak active and reserved KV exceeded 322,816 tokens on an engine in at least one run.",
             8.6, align="right")
    line(ax, 8, RIGHT, height - 23)
    text(ax, 8, height - 12, "W3   ·   Qwen-Plus B   ·   A100 simulation   ·   7P + 5D   ·   TP8",
         8.8, color=GRAY, align="left")
    text(ax, RIGHT, height - 12, f"{RATE}% of original arrival rate   ·   Mean over 10 seeds",
         8.8, color=GRAY, align="right")
    fig.savefig(OUT / (name + ".png"), dpi=600)
    fig.savefig(OUT / (name + ".pdf"), dpi=600,
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    data, flagged = measurements()
    render("w3-plusB-7p5d-latency", LATENCY, data, flagged)
    render("w3-plusB-7p5d-ttft-p90", ("ttft90",), data, flagged)
    render("w3-plusB-7p5d-tpot-p99", ("p99_ms",), data, flagged)
    render("w3-plusB-7p5d-reuse", REUSE, data, flagged)

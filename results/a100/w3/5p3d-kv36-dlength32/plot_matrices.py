"""Draw the W3 5P + 3D policy matrices from the 36% prefix sample replay."""
import csv
import math
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, FuncNorm
import numpy as np
from matplotlib.patches import Rectangle

OUT = Path(__file__).resolve().parent
P = ("PD", "Dynamic", "Fixed", "Length", "Cache", "Sticky", "Isolated", "Batch")
D = ("Length", "Cache", "Dynamic", "Fixed", "TPS", "Sticky", "Isolated", "Batch")
LIMIT = 322_816
FRACTION = 0.36
LATENCY = ("ttft90", "p99_ms")
REUSE = ("p_hit", "d_hit")
TITLES = {"ttft90": "P90 TTFT (s)", "p99_ms": "P99 TPOT (ms/token)",
          "p_hit": "Prefill KV token reuse (%)", "d_hit": "Decode KV token reuse (%)",
          "mean_wait": "Mean decode admission wait (ms/request)"}
INK, ORANGE, GRAY, RULE = "#15191d", "#bf4109", "#394957", "#8c9ba5"
BLUES = LinearSegmentedColormap.from_list(
    "latency", ["#103e66", "#316b94", "#78a7c8", "#bbd7e9", "#eff6fa"])
FONTS = {f.name for f in font_manager.fontManager.ttflist}
FONT = next(f for f in ("Times New Roman", "Liberation Serif", "DejaVu Serif") if f in FONTS)
plt.rcParams.update({"font.family": FONT, "pdf.fonttype": 42, "ps.fonttype": 42,
                     "text.color": INK, "savefig.facecolor": "white"})


def measurements():
    data = {metric: {} for metric in TITLES}
    flags = set()
    expected = set(product(P, D))
    with (OUT / "summary.csv").open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            k = r["P"], r["D"]
            if k not in expected:
                raise ValueError(f"Unexpected or duplicate cell: {k}")
            expected.remove(k)
            config = {"np": 5, "nd": 3, "rate": 1, "pct": 36, "seeds": 100,
                      "samples": 10, "routing_seeds": 10}
            if (any(float(r[field]) != value for field, value in config.items()) or
                    not math.isclose(float(r["sample_fraction"]), FRACTION)):
                raise ValueError(f"Unexpected replay configuration: {k}")
            count, peak = float(r["kv_over"]), float(r["kv_max"])
            if not (count.is_integer() and 0 <= count <= 100 and math.isfinite(peak)
                    and peak >= 0 and (count > 0) == (peak > LIMIT)):
                raise ValueError(f"Inconsistent KV statistics: {k}")
            if count:
                flags.add(k)
            for metric in TITLES:
                v = float(r[metric])
                if (not math.isfinite(v) or v < 0 or (metric in LATENCY and v == 0)
                        or (metric in REUSE and v > 1)):
                    raise ValueError(f"Invalid {metric}: {k}")
                data[metric][k] = v
    if expected:
        raise ValueError(f"Missing cells: {sorted(expected)}")
    return data, flags


def color_range(metric, data):
    # Only saturate the colors. Every cell retains its magnitude in the label.
    values = data[metric].values()
    if metric == "ttft90":
        return Normalize(min(1, math.floor(min(values))), 9, clip=True)
    if metric == "p99_ms":
        return Normalize(min(50, math.floor(min(values))), 110, clip=True)
    if metric == "mean_wait":
        # Include exact zeros and sub-ms values. Tick positions follow the same transform.
        return FuncNorm((lambda x: np.log1p(10*x), lambda y: np.expm1(y)/10),
                        vmin=0, vmax=200, clip=True)
    lo = min(50, 10 * math.floor(10 * min(values)))
    hi = max(90, 10 * math.ceil(10 * max(values)))
    return Normalize(lo, hi)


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


def scale(ax, top, norm, cmap, metric):
    x0, width = 282, 201
    ax.imshow([list(range(256))], cmap=cmap, aspect="auto", interpolation="bilinear",
              extent=(x0, x0 + width, top + 6, top), zorder=0)
    ticks = (0, .1, 1, 10, 200) if metric == "mean_wait" else norm.inverse(np.linspace(0, 1, 5))
    for i, tick in enumerate(ticks):
        x = x0 + width * float(norm(tick))
        label = ("≥" if i == len(ticks) - 1 and metric not in REUSE else "") + f"{tick:g}"
        ax.plot([x, x], [top + 6, top + 8], color=GRAY, lw=.45)
        text(ax, x, top + 13, label, 8, color=GRAY)


def cell_label(v, metric):
    if metric == "mean_wait" and 0 < v < .001:
        return "<0.001"
    if v < 100 and metric in ("ttft90", "mean_wait", "p99_ms"):
        places = 3
    else:
        places = 2 if v < 1000 else 1
    return f"{v:,.{places}f}"


def panel(ax, top, metric, values, flags, norm, prefix):
    reuse = metric in REUSE
    cmap = BLUES.reversed() if reuse else BLUES
    text(ax, 8, top + 10, prefix + TITLES[metric], 13, bold=True, align="left")
    scale(ax, top + 1, norm, cmap, metric)
    mid = (X0 + RIGHT) / 2
    text(ax, mid, top + 30, "Decode policy", 10, bold=True)
    line(ax, X0, mid - 38, top + 30)
    line(ax, mid + 38, RIGHT, top + 30)
    text(ax, X0 - 7, top + 48, "Prefill", 9.6, bold=True, align="right")
    feasible = (v for k, v in values.items() if k not in flags)
    best = (max if reuse else min)(feasible, default=None)
    for j, d in enumerate(D):
        x = X0 + j * CW
        text(ax, x + CW / 2, top + 48, d, 9.2, bold=d == "Length")
        for i, p in enumerate(P):
            y = top + 60 + i * RH
            if j == 0:
                text(ax, X0 - 7, y + RH / 2, p, 9.2, align="right")
            raw = values[p, d]
            winner = (p, d) not in flags and raw == best
            v = raw * 100 if reuse else raw
            bg = cmap(norm(v))
            lum = sum(w * ((c + .055) / 1.055) ** 2.4
                      for w, c in zip((.2126, .7152, .0722), bg[:3]))
            fg = "white" if lum < .19 else INK
            if winner:
                bg, fg = ORANGE, "white"
            swatch(ax, x + .35, y + .35, CW - .7, RH - .7, bg)
            label = cell_label(v, metric) + ("†" if (p, d) in flags else "")
            text(ax, x + CW / 2, y + RH / 2, label, 9.3, color=fg, bold=winner)


def render(name, metrics, values, flags, norms):
    reuse = metrics[0] in REUSE
    height = 10 + len(metrics) * PANEL_H + (len(metrics) - 1) * 23 + 72
    fig = plt.figure(figsize=(W / 72, height / 72))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, W), ylim=(height, 0))
    ax.set_axis_off()
    for i, m in enumerate(metrics):
        prefix = ("(a)  ", "(b)  ")[i] if len(metrics) == 2 else ""
        panel(ax, 10 + i * (PANEL_H + 23), m, values[m], flags, norms[m], prefix)
    y = height - 58
    if len(flags) < len(P) * len(D):
        swatch(ax, 9, y - 3.6, 10, 7.2, ORANGE)
        label = ("Highest" if reuse else "Lowest") + " mean among pairs within the GPU KV limit"
        text(ax, 23, y, label, 8.6, bold=True, align="left")
    else:
        text(ax, 9, y, "Every pair exceeded the GPU KV limit", 8.6, bold=True, align="left")
    text(ax, RIGHT, y, "Mean over 10 trace samples × 10 routing seeds",
         8.6, align="right")
    if flags:
        text(ax, 9, y + 13, f"†  Peak active and reserved KV exceeded {LIMIT:,} tokens on an engine in at least one of 100 runs.",
             8.6, align="left")
    text(ax, 9, y + 26, "Length settings", 8.6, bold=True, align="left")
    text(ax, 76, y + 26, "Prefill   24K, 100% extension       ·       Decode   32K, 0% extension", 8.6, align="left")
    line(ax, 8, RIGHT, height - 22)
    text(ax, 8, height - 11, "W3   ·   Qwen-Plus B   ·   A100 simulation   ·   5P + 3D   ·   TP8",
         8.8, color=GRAY, align="left")
    text(ax, RIGHT, height - 11, f"{FRACTION:.0%} prefix-aware sampling   ·   Original timestamps",
         8.8, color=GRAY, align="right")
    fig.savefig(OUT / (name + ".png"), dpi=600)
    fig.savefig(OUT / (name + ".pdf"), dpi=600,
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    data, flagged = measurements()
    norms = {metric: color_range(metric, data) for metric in TITLES}
    for name, panels in (("latency", LATENCY), ("ttft-p90", ("ttft90",)),
                         ("tpot-p99", ("p99_ms",)), ("reuse", REUSE),
                         ("wait", ("mean_wait",))):
        render(name, panels, data, flagged, norms)

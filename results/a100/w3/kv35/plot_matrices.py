"""Render both W3 topologies from summary.csv, sharing scales per metric."""
import csv
import math
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle

OUT = Path(__file__).resolve().parent
P = ("PD", "Dynamic", "Fixed", "Length", "Cache", "Sticky", "Isolated", "Batch")
D = ("Length", "Cache", "Dynamic", "Fixed", "TPS", "Sticky", "Isolated", "Batch")
LIMIT = 322_816
SPLITS = ((6, 6), (7, 5))
FRACTION = 0.35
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


def measurements():
    data = {split: {metric: {} for metric in TITLES} for split in SPLITS}
    flags = {split: set() for split in SPLITS}
    expected = set(product(SPLITS, P, D))
    with (OUT / "summary.csv").open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            split = int(r["np"]), int(r["nd"])
            k = r["P"], r["D"]
            if (split, *k) not in expected:
                raise ValueError(f"Unexpected or duplicate cell: {split}, {k}")
            expected.remove((split, *k))
            if (int(r["seeds"]) != 100 or float(r["rate"]) != 1 or
                    not math.isclose(float(r["sample_fraction"]), FRACTION)):
                raise ValueError(f"Unexpected replay configuration: {split}, {k}")
            count, peak = int(r["kv_over"]), float(r["kv_max"])
            if not (0 <= count <= 100 and math.isfinite(peak) and peak >= 0
                    and (count > 0) == (peak > LIMIT)):
                raise ValueError(f"Inconsistent KV statistics: {split}, {k}")
            if count:
                flags[split].add(k)
            for metric in TITLES:
                v = float(r[metric])
                valid = (0 <= v <= 1) if metric in REUSE else (math.isfinite(v) and v > 0)
                if not valid:
                    raise ValueError(f"Invalid {metric}: {split}, {k}")
                data[split][metric][k] = v * (100 if metric in REUSE else 1)
    if expected:
        raise ValueError(f"Missing cells: {sorted(expected)}")
    return data, flags


def color_range(metric, data):
    # Both panels for this metric use one scale. Saturate latency colors only,
    # keeping the numeric labels for outlying strategies.
    values = [v for split in SPLITS for v in data[split][metric].values()]
    if metric == "ttft90":
        return Normalize(min(1, math.floor(min(values))), 7, clip=True)
    if metric == "p99_ms":
        return Normalize(min(38, math.floor(min(values))), 66, clip=True)
    lo = min(50, 10 * math.floor(min(values) / 10))
    hi = max(90, 10 * math.ceil(max(values) / 10))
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
    best = (max if reuse else min)(values.values())
    for j, d in enumerate(D):
        x = X0 + j * CW
        text(ax, x + CW / 2, top + 48, d, 9.2)
        for i, p in enumerate(P):
            y = top + 60 + i * RH
            if j == 0:
                text(ax, X0 - 7, y + RH / 2, p, 9.2, align="right")
            v = values[p, d]
            winner = v == best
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


def render(split, metrics, values, flags, norms):
    np, nd = split
    reuse = metrics[0] in REUSE
    height = 10 + len(metrics) * PANEL_H + (len(metrics) - 1) * 23 + 59
    fig = plt.figure(figsize=(W / 72, height / 72))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, W), ylim=(height, 0))
    ax.set_axis_off()
    for i, m in enumerate(metrics):
        prefix = ("(a)  ", "(b)  ")[i] if len(metrics) == 2 else ""
        panel(ax, 10 + i * (PANEL_H + 23), m, values[m], flags, norms[m], prefix)
    y = height - 45
    swatch(ax, 9, y - 3.6, 10, 7.2, ORANGE)
    label = ("Highest" if reuse else "Lowest") + " mean across all 64 policy pairs"
    text(ax, 23, y, label, 8.6, bold=True, align="left")
    text(ax, RIGHT, y, "Mean over 10 trace samples × 10 routing seeds",
         8.6, align="right")
    if flags:
        text(ax, 9, y + 13, f"†  Peak active and reserved KV exceeded {LIMIT:,} tokens on an engine in at least one of 100 runs.",
             8.6, align="left")
    line(ax, 8, RIGHT, height - 22)
    text(ax, 8, height - 11, f"W3   ·   Qwen-Plus B   ·   A100 simulation   ·   {np}P + {nd}D   ·   TP8",
         8.8, color=GRAY, align="left")
    text(ax, RIGHT, height - 11, f"{FRACTION:.0%} prefix-aware sampling   ·   Original timestamps",
         8.8, color=GRAY, align="right")
    suffix = "reuse" if reuse else "latency"
    if len(metrics) == 1:
        suffix = {"ttft90": "ttft-p90", "p99_ms": "tpot-p99"}[metrics[0]]
    name = f"w3-{np}p{nd}d-" + suffix
    fig.savefig(OUT / (name + ".png"), dpi=600)
    fig.savefig(OUT / (name + ".pdf"), dpi=600,
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    data, flagged = measurements()
    norms = {metric: color_range(metric, data) for metric in TITLES}
    for split in SPLITS:
        for metrics in (LATENCY, REUSE, ("ttft90",), ("p99_ms",)):
            render(split, metrics, data[split], flagged[split], norms)

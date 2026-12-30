"""Plot W3 5P + 3D latency and capacity from the complete sampling sweep."""
import csv
from itertools import product
from math import ceil, floor, isfinite, log10
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, NullLocator

ROOT = Path(__file__).resolve().parent
from analysis5 import COARSE, RATES
FRACTIONS = COARSE
ZOOM = tuple(i for i in RATES if 25<=i<=40)
PREFILL = ("Cache", "PD")
DECODE = ("Cache", "Dynamic", "Length", "TPS", "Sticky")
LIMIT = 322_816
INK, GREY, RULE = "#15191d", "#435560", "#8c9ba5"
BLUE, ORANGE = "#174d78", "#bf4109"
STYLE = {
    "Cache": (BLUE, "o", "-"),
    "PD": (ORANGE, "s", (0, (4, 1.5))),
    "Dynamic": (ORANGE, "s", (0, (4, 1.5))),
    "Length": ("#057d68", "^", "-"),
    "TPS": ("#824e91", "D", (0, (4, 1, 1, 1))),
    "Sticky": ("#916311", "v", (0, (1.4, 1.2))),
}


def load():
    expected = set(product(RATES, PREFILL, DECODE))
    data = {}
    with (ROOT / "summary.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            pct = float(row["pct"])
            key = pct, row["P"], row["D"]
            if key not in expected:
                raise ValueError(f"Unexpected or duplicate cell {key}")
            expected.remove(key)
            record = {name: float(row[name]) for name in
                      ("ttft90", "p_wait90", "p99_ms", "kv_over", "seeds")}
            if not all(isfinite(x) and x >= 0 for x in record.values()):
                raise ValueError(f"Invalid data in {key}")
            runs = 10 if pct == 100 else 100
            over = record["kv_over"]
            if record["seeds"] != runs or not over.is_integer() or over > runs:
                raise ValueError(f"Unexpected repetition or violation count in {key}")
            if "kv_max" in row and (float(row["kv_max"]) > LIMIT) != bool(over):
                raise ValueError(f"Inconsistent capacity flag in {key}")
            for name, val in (("np", 5), ("nd", 3), ("rate", 1)):
                if name in row and float(row[name]) != val:
                    raise ValueError(f"Unexpected {name} in {key}")
            data[key] = record
    if expected:
        raise ValueError(f"Missing {len(expected)} policy cells")
    return data


def scale(axes, values, decode):
    """Preserve the low-latency band, compress only a long overload tail."""
    low, high = min(values), max(values)
    knee = 80 if decode else 5
    bottom = 0 if not decode else max(0, 10 * floor((low - 3) / 10))
    if high <= knee * 2 or bottom >= knee:
        pad = max(1 if decode else .1, (high - bottom) * .07)
        for ax in axes:
            ax.set_ylim(bottom - (0 if decode else .65 * pad), high + pad)
            ax.yaxis.set_major_locator(MaxNLocator(7, steps=[1, 2, 2.5, 5, 10]))
        return ""
    decades = log10(high / knee)
    linear = max(1, 1.4 * decades) * knee / (knee - bottom)
    stride = 10 if decode else 1
    ticks = list(range(bottom, knee + 1, stride))
    # Space labels in transformed coordinates, with the same transition on both panels.
    for power in range(ceil(log10(high)) + 1):
        for mult in (1, 1.5, 2, 3, 5, 7):
            t = mult * 10**power
            if knee < t <= 1.04 * high and log10(t / ticks[-1]) > .095 * max(1, 1.5 * decades):
                ticks.append(t)
    for ax in axes:
        ax.set_yscale("symlog", base=10, linthresh=knee, linscale=.9 * linear)
        ax.set_ylim(bottom if decode else -.28, high * (1.24 ** max(1, decades)))
        ax.set_yticks(ticks, [f"{t:,g}" for t in ticks])
        ax.yaxis.set_minor_locator(NullLocator())
        ax.axhline(knee, lw=.65, ls=(0, (3, 2)), color=RULE, zorder=1)
    return f"Log scale above {knee} " + ("ms/token" if decode else "s")


def line_style(name):
    color, marker, ls = STYLE[name]
    return dict(color=color, marker=marker, ls=ls, lw=1.25, ms=5, mew=.58, mec="white")


def series(ax, strip, ys, name, metric, row):
    values = [r[metric] for r in ys]
    style = line_style(name)
    color = style["color"]
    ax.plot(FRACTIONS, values, **style, markevery=[i for i, r in enumerate(ys) if not r["kv_over"]],
            zorder=3 if name == "Cache" else 2)
    bad = [(x, v) for x, v, r in zip(FRACTIONS, values, ys) if r["kv_over"]]
    if bad:
        ax.scatter(*zip(*bad), s=34, color="white", marker="o", linewidths=0, zorder=4)
        ax.scatter(*zip(*bad), s=21, color=color, marker="x", linewidths=1.15, zorder=5)
    # Shared x positions make coincident line markers independently auditable.
    for x, r in zip(FRACTIONS, ys):
        pct = 100 * r["kv_over"] / r["seeds"]
        if pct:
            strip.text(x, row, f"{pct:.0f}", ha="center", va="center",
                       fontsize=7.6, color=ORANGE, fontweight="bold")
        else:
            strip.scatter(x, row, s=4, linewidths=0, color="#9baab3")


def figure(data, decode):
    policies = DECODE if decode else PREFILL
    panels = (("(a)  Cache prefill", "p99_ms"), ("(b)  PD prefill", "p99_ms")) if decode else (
        ("(a)  Time to first token", "ttft90"), ("(b)  Prefill queueing time", "p_wait90"))
    height = 4.68 if decode else 4.21
    fig = plt.figure(figsize=(7.45, height))
    fig.text(.026, 1 - .18 / height, "Decode routing" if decode else "Prefill routing with Cache decode",
             fontsize=11.2, weight="bold", va="center")
    handles = [Line2D([], [], label=name, **line_style(name)) for name in policies]
    handles.append(Line2D([], [], ls="", marker="x", ms=5.3, color=INK,
                          mew=1.1, label="GPU KV limit exceeded"))
    fig.legend(handles=handles, loc="center right", bbox_to_anchor=(.988, 1 - .18 / height),
               ncol=len(handles), borderaxespad=0, handlelength=1.63, frameon=False, fontsize=9.1,
               columnspacing=1.2, handletextpad=.42)
    axes = []
    values = []
    for j, (title, metric) in enumerate(panels):
        x = (.101, .588)[j]
        ax = fig.add_axes((x, 1 - 2.75 / height, .394, 2.08 / height))
        axes.append(ax)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dce2e6", lw=.45)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(title, fontsize=10.8, pad=7)
        ax.set_xticks(FRACTIONS)
        ax.tick_params(axis="x", labelsize=8.1, length=2.4, width=.55, pad=3)
        ax.tick_params(axis="y", labelsize=8.7, length=2.4, width=.55, pad=3)
        ax.set_ylabel("P99 TPOT (ms/token)" if decode else "P90 latency (s)", fontsize=10, labelpad=4)
        ax.set_xlabel("Requests sampled (%)", fontsize=9.8, labelpad=3.5)
        strip = fig.add_axes((x, .46 / height, .394, (.156 * len(policies)) / height))
        strip.set_ylim(len(policies)-.5, -.5)
        strip.set_yticks(range(len(policies)), policies)
        strip.tick_params(axis="y", length=0, labelsize=8.2, pad=4)
        strip.set_xticks([])
        strip.spines[:].set_visible(False)
        for i in range(0, len(policies), 2):
            strip.axhspan(i-.5, i+.5, color="#f2f5f7", ec="none", zorder=0)
        for i, name in enumerate(policies):
            p, d = (PREFILL[j], name) if decode else (name, "Cache")
            samples = [data[r, p, d] for r in FRACTIONS]
            values.extend(r[metric] for r in samples)
            series(ax, strip, samples, name, metric, i)
        for a in (ax, strip):
            a.set_xlim(17, 103) if FRACTIONS == COARSE else a.set_xlim(24,41)
    note = scale(axes, values, decode)
    fig.text(.53, .5 * ((height - 3.19) + .46 + .156 * len(policies)) / height,
             "Runs above the GPU KV limit (%)   ·   Dots indicate zero", fontsize=8.7, color=GREY,
             ha="center", va="center")
    fig.add_artist(Line2D([.025, .982], [.37 / height] * 2, transform=fig.transFigure,
                          lw=.45, color=RULE))
    footer = "W3   ·   Qwen-Plus B   ·   5P + 3D   ·   A100 TP8"
    fig.text(.025, .195 / height, footer, fontsize=8.2, color=GREY, va="center")
    fig.text(.982, .195 / height, "    ·    ".join(filter(None, (
        note, ("100 runs per point, 10 for the full trace" if FRACTIONS == COARSE else "100 runs per point")))), ha="right", va="center", color=GREY, fontsize=8.2)
    name = "decode" if decode else "prefill"
    if FRACTIONS == ZOOM:
        name += "-detail"
    fig.savefig(ROOT / (name + ".png"), dpi=600)
    fig.savefig(ROOT / (name + ".pdf"), metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def main():
    fonts = {font.name for font in font_manager.fontManager.ttflist}
    family = next(f for f in ("Times New Roman", "Liberation Serif", "DejaVu Serif") if f in fonts)
    plt.rcParams.update({"font.family": family, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.linewidth": .65, "text.color": INK, "axes.labelcolor": INK,
                         "axes.edgecolor": INK, "xtick.color": INK, "ytick.color": INK})
    data = load()
    global FRACTIONS
    for FRACTIONS in (COARSE, ZOOM):
        figure(data, True)
        figure(data, False)


if __name__ == "__main__":
    main()

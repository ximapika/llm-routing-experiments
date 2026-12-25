"""Draw all W2-KV service × engine combinations from paired summary CSVs."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import colors, pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np


def plot(root):
    grids = []
    for folder in ("e3", "e3-96gpu"):
        with (root / folder / "comparison.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        services = list(dict.fromkeys(r["routing"] for r in rows))
        engines = list(dict.fromkeys(r["engine"] for r in rows))
        index = {(r["routing"], r["engine"]): r for r in rows}
        if len(index) != len(rows) or (len(services), len(engines), len(rows)) != (8, 10, 80):
            raise ValueError("Expected one row for each W2 policy combination")
        cells = [[index[s, e] for e in engines] for s in services]
        values = np.array([[float(r["new_ttft_p90_ms"]) / 1000 for r in row] for row in cells])
        grids.append((services, engines, cells, values))

    span = colors.LogNorm(min(g[-1].min() for g in grids), max(g[-1].max() for g in grids))
    palette = colors.LinearSegmentedColormap.from_list(
        "latency", ["#e1f5ee", "#9dd8d5", "#468ead", "#284e7b", "#122744"])
    ink = "#152e47"
    fig, axes = plt.subplots(2, 1, figsize=(10.8, 9.3))
    fig.subplots_adjust(left=.117, right=.977, top=.848, bottom=.07, hspace=.42)
    fig.text(.026, .953, "W2   /   P90 time to first token (s)", size=19, weight="bold", color=ink)
    fig.text(.027, .918, "Long prompts grouped by 32K prefix    ·    Rows are services, columns are engines"
             "    ·    Lower is better", size=11, color="#526378")
    for ax, title, (services, engines, cells, values) in zip(axes, ("144 GPUs", "96 GPUs"), grids):
        ax.imshow(values, cmap=palette, norm=span, aspect="auto")
        ax.set_xticks(range(10))
        ax.set_yticks(range(8))
        ax.set_xticklabels([e + (" †" if all(r[j]["comparable"] == "False" for r in cells) else "")
                            for j, e in enumerate(engines)])
        ax.set_yticklabels([s + (" †" if all(c["comparable"] == "False" for c in cells[i]) else "")
                            for i, s in enumerate(services)])
        ax.tick_params(top=False, bottom=False, left=False, labeltop=True, labelbottom=False,
                       pad=6, labelsize=10.5, labelcolor=ink)
        for edge in ax.spines.values():
            edge.set_visible(False)
        for x in np.arange(.5, 9, 1):
            ax.axvline(x, color="white", lw=1.3)
        for y in np.arange(.5, 7, 1):
            ax.axhline(y, color="white", lw=1.3)
        ax.text(-.103, 1.04, title, fontsize=11, weight="bold", transform=ax.transAxes, color=ink)
        for (i, j), v in np.ndenumerate(values):
            best = cells[i][j]["new_rank"] == "1"
            if best:
                ax.add_patch(Rectangle((j-.465, i-.46), .93, .92, edgecolor="#c1430a",
                                       facecolor="none", lw=2.1))
            ax.text(j, i, f"{v:.3f}" if v < 10 else f"{v:.2f}", ha="center", va="center",
                    color=ink if span(v) < .48 else "white", fontsize=10.7,
                    weight="bold" if best else "normal")
    fig.text(.027, .021, "Orange outline marks the best ranked pair.   † Excluded from ranking."
             "   Both grids share a log color scale.", color="#526378", fontsize=10.5)
    for extension in ("png", "pdf"):
        fig.savefig(root / ("all-policies." + extension), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/w2-kv"))
    plot(parser.parse_args().root)

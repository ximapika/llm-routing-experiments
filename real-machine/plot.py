"""Per-request live vs. independently re-routed H20 predictions (no raw prompts)."""
import argparse
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
from matplotlib.lines import Line2D


CASES = [
    ("calibrate-Cache-Cache", "Spaced · Cache × Cache", "#20669b", "o"),
    ("burst-Cache-Cache", "Burst · Cache × Cache", "#008971", "^"),
    ("burst-Weighted-Fixed", "Burst · Weighted × Fixed", "#be5829", "s"),
]


def plot(job, index=1, *, multi_prefill=False):
    suffix = ".all" if index == 0 else "" if index == 1 else f".round{index}"
    data = []
    root = job / ("paired-multi" if multi_prefill else "paired")
    for case, label, color, marker in CASES:
        paths = sorted(root.glob(f"{case}*-jobs.csv")) if index == 0 else [root/f"{case}{suffix}-jobs.csv"]
        rows = []
        for path in paths:
            with path.open() as f:
                rows.extend(csv.DictReader(f))
        data.append((rows,label,color,marker))
    mpl.rcParams.update({"font.size":9, "axes.linewidth":.65, "font.family":"DejaVu Sans",
                         "svg.fonttype":"none", "svg.hashsalt":"paired-v1", "pdf.fonttype":42})
    fig, axes = plt.subplots(1,2,figsize=(7.7,4.1))
    fig.subplots_adjust(left=.1,right=.98,top=.8,bottom=.145,wspace=.28)
    for ax,metric,unit,ticks in (
            (axes[0],"ttft","ms",[20,50,100,200,500,1000,2000,5000,10000]),
            (axes[1],"tpot","ms/token",[5,10,20,50,100,200,500,1000,2000])):
        values = []
        for rows,_,color,marker in data:
            x,y = f"real_{metric}_ms",f"sim_{metric}_ms"
            paired = [(float(r[x]),float(r[y])) for r in rows if r[x] and r[y]]
            xs,ys = zip(*paired)
            values.extend(xs+ys)
            ax.scatter(xs,ys,c=color,marker=marker,s=24,alpha=.78,
                       linewidths=.45,edgecolors="white",zorder=3)
        lo,hi = min(values)*.76,max(values)*1.27
        ax.set(xscale="log",yscale="log",xlim=(lo,hi),ylim=(lo,hi),aspect="equal",
               xlabel=f"Measured ({unit})",ylabel=f"Simulated ({unit})")
        for axis in (ax.xaxis,ax.yaxis):
            axis.set_major_locator(FixedLocator([v for v in ticks if lo<v<hi]))
            axis.set_major_formatter(FuncFormatter(lambda v,_: f"{v:g}"))
            axis.set_minor_formatter(NullFormatter())
        ax.plot([lo,hi],[lo,hi],ls="--",lw=1,color="#526377",zorder=2)
        ax.grid(which="major",color="#dce2eb",lw=.55)
        ax.tick_params(which="both",labelsize=8,color="#8395a7")
        ax.tick_params(which="minor",length=0)
        ax.spines[["right","top"]].set_visible(False)
        ax.set_title(f"{metric.upper()}  ·  n = {len(values)//2}",fontsize=10,pad=7)
    handles = [Line2D([],[],marker=m,color=c,linestyle="",label=l,markersize=5) for _,l,c,m in data]
    handles.append(Line2D([],[],ls="--",lw=1,color="#526377",label="Parity"))
    fig.legend(handles=handles,loc="upper center",ncol=4,frameon=False,
               fontsize=8.4,columnspacing=1.3,handletextpad=.4,handlelength=1.3)
    for ext in ("png","pdf","svg"):
        fig.savefig(root/f"latency{suffix}.{ext}",dpi=320,bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("trial",type=Path)
    p.add_argument("--index",type=int,default=1)
    p.add_argument("--multi-prefill", action="store_true")
    args = p.parse_args()
    plot(args.trial,args.index,multi_prefill=args.multi_prefill)

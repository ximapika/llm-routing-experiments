"""Build only the 8 by 9 paper figure. The original 8 by 8 release stays separate."""
from itertools import product
from math import isclose

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Rectangle

from analyze import (ROOT, LIMIT, SAMPLES, SEEDS, aggregation, audit_input,
                     rows, validate, write)

P = ("PD", "Dynamic", "Fixed", "Length", "Cache", "Sticky", "Isolated", "Batch")
D = ("Length", "Cache", "Dynamic", "Fixed", "TPS", "Sticky", "Isolated", "Batch",
     "DenseBalanced")
KEYS = ("ttft90", "p99_ms")
FIELDS = ("P", "D", "np", "nd", "pct", "rate", "samples", "routing_seeds", "seeds",
          "ttft90", "p99_ms", "pure99", "d_hit_pct", "transfer_mean_ms",
          "kv_max", "kv_over", "p_over", "d_over")


def aggregate():
    masks = audit_input()
    base = {(r["P"], r["D"]): r for r in rows(ROOT/"summary.csv")}
    if not __debug__:
        raise RuntimeError("Run without -O to enable integrity checks")
    assert set(base) == set(product(P, D[:-1]))
    data = {k: {} for k in product(P, D)}
    for file, names in [("runs.csv", D[:-1]), ("densebalanced-runs.csv", D[-1:])]:
        if (ROOT/file).exists():
            raise ValueError(f"Unexpected uncompressed input: {file}. Use the two published .csv.gz files.")
        for r in rows(ROOT/file):
            assert r["D"] in names and r["pct"] == 36
            validate(r, masks[36, r["sample"]])
            g = data[r["P"], r["D"]]
            pair = r["sample"], r["seed"]
            assert pair not in g
            g[pair] = r
    expected = set(product(SAMPLES, SEEDS))
    out = {}
    for (p, d), runs in data.items():
        assert runs.keys() == expected
        result = aggregation(p, d, list(runs.values()))
        if (p, d) in base:
            for f in FIELDS[2:]:
                assert isclose(result[f], base[p,d][f], rel_tol=1e-12), (p, d, f)
        out[p,d] = {f:result[f] for f in FIELDS}
    for (p, d), r in out.items():
        r["p99_vs_dynamic_pct"] = 100*(1 - r["p99_ms"]/out[p, "Dynamic"]["p99_ms"])
        r["wins_vs_dynamic"] = sum(data[p,d][k]["p99_ms"] < data[p,"Dynamic"][k]["p99_ms"]
                                   for k in expected)
        assert (r["kv_max"] > LIMIT) == (r["kv_over"] > 0)
        assert r["seeds"] == 100
    write("latency-sigcomm.csv", out.values())
    return out


# Coordinates in PDF points. The graphic spans the text block in a two-column paper.
W, H = 503.28, 400
X, RH, CW = 52, 16.2, 46.7
INK, RULE, RUST = "#10171d", "#738592", "#a4380a"
CMAP = LinearSegmentedColormap.from_list("latency",
    [(0, "#103a5c"), (.214, "#2f648a"), (.30, "#7ca9c6"),
     (.55, "#a9cde1"), (1, "#f0f5f8")])
SPECS = (("ttft90", "(a)  P90 TTFT (s)", (1, 3, 5, 7, 9)),
         ("p99_ms", "(b)  P99 TPOT (ms/token)", (40, 60, 80, 100, 120)))
font_names = {f.name for f in font_manager.fontManager.ttflist}
font = next(f for f in ("Times New Roman", "Liberation Serif", "DejaVu Serif") if f in font_names)
plt.rcParams.update({"font.family":font, "font.size":10, "pdf.fonttype":42,
                     "pdf.use14corefonts":False, "text.color":INK, "savefig.facecolor":"white"})


def draw(table):
    fig = plt.figure(figsize=(W/72, H/72), dpi=144)
    ax = fig.add_axes((0,0,1,1), xlim=(0,W), ylim=(H,0))
    ax.set_axis_off()
    labels = []
    def text(x,y,s,size=10,bold=False,align="center",color=INK):
        a = ax.text(x,y,s,fontsize=size,fontweight="bold" if bold else "normal",
                    ha=align,va="center",color=color)
        labels.append(a)
    def rect(x,y,w,h,c,edge="none",lw=0):
        ax.add_patch(Rectangle((x,y),w,h,facecolor=c,edgecolor=edge,lw=lw))
    def rule(x1,x2,y,c=RULE,lw=.5):
        ax.plot([x1,x2],[y,y],color=c,lw=lw,solid_capstyle="butt")
    def framed(x,y,w,h):
        rect(x,y,w,h,RUST)
        rect(x+1.4,y+1.4,w-2.8,h-2.8,"none","white",.65)
    def luminance(c):
        return sum(w*(v/12.92 if v<=.04045 else ((v+.055)/1.055)**2.4)
                   for w,v in zip((.2126,.7152,.0722),to_rgb(c)))
    def ink(bg):
        light=(luminance(bg)+.05)
        return "white" if 1.05/light >= 4.5 else "#000000"
    for top,(field,title,ticks) in zip((2,192),SPECS):
        text(2,top+10,title,12.5,True,"left")
        bx,bw=300,183
        # Use vector segments instead of embedding an image in the PDF.
        for j in range(180):
            rect(bx+j*bw/180,top+1,bw/180+.6,5,CMAP(j/179))
        for j,t in enumerate(ticks):
            x=bx+j*bw/4
            rect(x-.23,top+6,.46,2,INK)
            text(x,top+13.6,("≥" if j==4 else "")+str(t))
        text(277,top+26,"Decode policy",10.5,True)
        rule(X,239,top+26)
        rule(315,W-2,top+26)
        text(X-5,top+40,"Prefill",10,True,"right")
        best=min(r[field] for r in table.values() if not r["kv_over"])
        for j,d in enumerate(D):
            last=j==len(D)-1
            left=X+j*CW+(3 if last else 0)
            width=(W-2-left) if last else CW
            text(left+width/2,top+40,d,10,last)
            for i,p in enumerate(P):
                y=top+48+i*RH
                if j==0:
                    text(X-5,y+RH/2,p,10,False,"right")
                r=table[p,d]
                v=r[field]
                win=not r["kv_over"] and v==best
                c=CMAP((v-ticks[0])/(ticks[-1]-ticks[0]))
                fg=ink(c)
                box=(left+.32,y+.32,width-.64,RH-.64)
                if win:
                    framed(*box)
                    fg="white"
                else:
                    rect(*box,c)
                prec=3 if field=="ttft90" and v<100 else (2 if v<1000 else 1)
                s=f"{v:,.{prec}f}"+("†" if r["kv_over"] else "")
                text(left+width/2,y+RH/2,s,10,win,color=fg)
    framed(2,379,18,12)
    text(25,385,"Lowest mean within the KV limit",10,True,"left")
    text(W-2,385,"†  GPU KV limit exceeded in at least one of 100 replays.",10,False,"right")
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    boxes=[a.get_window_extent(renderer) for a in labels]
    for i,b in enumerate(boxes):
        assert fig.bbox.contains(*b.p0) and fig.bbox.contains(*b.p1), labels[i].get_text()
        for j in range(i):
            if b.overlaps(boxes[j]):
                raise ValueError((labels[i].get_text(),labels[j].get_text()))
    print("Font",font,"labels",len(labels),"no text collisions")
    fig.savefig(ROOT/"latency-sigcomm.pdf",metadata={"Creator":"Matplotlib","Title":"W3 routing latency","CreationDate":None})
    fig.savefig(ROOT/"latency-sigcomm.png",dpi=600)
    plt.close(fig)


if __name__=="__main__":
    measured=aggregate()
    for f in KEYS:
        best=min(r[f] for r in measured.values() if not r["kv_over"])
        print(f,best,[k for k,r in measured.items() if r[f]==best and not r["kv_over"]])
    draw(measured)

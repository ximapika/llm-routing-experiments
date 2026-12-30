"""W3 two-scale scatter. Keep all strategies visible and rank within GPU capacity."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager, pyplot as plt
from matplotlib.ticker import NullFormatter, NullLocator
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from report import pack,coordinate,frontier

ROOT=Path(__file__).resolve().parent
INK,BLUE,ORANGE,GREY='#15191d','#174d78','#bf4109','#636d75'
fonts={f.name for f in font_manager.fontManager.ttflist}
font=next(f for f in ('Times New Roman','Liberation Serif','DejaVu Serif') if f in fonts)
plt.rcParams.update({'font.family':font,'font.size':9,'axes.linewidth':.7,'axes.edgecolor':INK,
                     'text.color':INK,'axes.labelcolor':INK,'pdf.fonttype':42,'ps.fonttype':42,
                     'xtick.color':INK,'ytick.color':INK})
cells,_=pack()
pts={k:coordinate(v) for k,v in cells.items()}
front=frontier(cells)
over={k for k,r in cells.items() if int(r['kv_over'])}
assert front and not front & over
fig=plt.figure(figsize=(7,3.6))
a,b=[fig.add_axes(box) for box in ((.105,.18,.325,.625),(.525,.18,.455,.625))]
a.set(xscale='log',yscale='log',xlim=(1,750),ylim=(29,7200))
b.set(xlim=(1,7.4),ylim=(37,66))
low={k for k,(x,y) in pts.items() if 1<=x<=7.4 and 37<=y<=66}
assert len(low)==48 and front<=low
a.set_xticks([1,3,10,30,100,300],labels=['1','3','10','30','100','300'])
a.set_yticks([40,100,300,1000,3000],labels=['40','100','300','1,000','3,000'])
b.set_xticks([1,2,3,4,5,6,7])
b.set_yticks([40,45,50,55,60,65])
a.add_patch(Rectangle((1.07,36),6.4,31,linewidth=.7,linestyle=(0,(3,3)),edgecolor=GREY,facecolor='none'))
legend=[]
for ax,subtitle in [(a,'(a)  All 64 combinations'),(b,'(b)  Detail of the low-latency region')]:
    ax.spines[['top','right']].set_visible(False)
    ax.set_title(subtitle,fontsize=10.5,pad=7)
    ax.tick_params(length=3,pad=3,width=.55)
    ax.set_xlabel('P90 TTFT (s)',fontsize=10.5,labelpad=5)
    for axis in (ax.xaxis,ax.yaxis):
        axis.set_minor_formatter(NullFormatter())
        axis.set_minor_locator(NullLocator())
    for group,color,marker,label in [(set(pts)-front-over,BLUE,'o','Other strategies'),
                                    (over,GREY,'x','GPU KV limit exceeded'),
                                    (front,ORANGE,'D','Pareto-optimal')]:
        coords=sorted({pts[k] for k in group if ax is a or k in low})
        if not coords:continue
        args={'linewidths':1,'color':color} if marker=='x' else {'edgecolor':'white','color':color,'linewidths':.55}
        obj=ax.scatter(*zip(*coords),marker=marker,s=(23 if marker=='o' else 29) if ax is b else 18,**args)
        if ax is a:legend.append((obj,label))
a.set_ylabel('P99 TPOT (ms/token)',fontsize=10.5,labelpad=5)
legend=legend[-1:]+legend[:-1]
fig.legend(*zip(*legend),loc='upper center',bbox_to_anchor=(.52,.998),fontsize=9.8,frameon=False,ncol=3,
           columnspacing=1.7,handlelength=1.25,handletextpad=.4,borderaxespad=.4,markerscale=1.25)
def note(ax,xy,offset,label,colour=INK,ha='left',size=8.6):
    ax.annotate(label,xy,xytext=offset,textcoords='data',ha=ha,va='center',fontsize=size,color=colour,
        arrowprops=dict(arrowstyle='-',color=colour,lw=.65,shrinkA=2,shrinkB=4),zorder=5)
note(a,(7.45,65),(14,145),'Detail (b)')
note(a,pts['Cache','Batch'],(3.5,4200),'D = Batch')
note(a,pts['Isolated','Isolated'],(2.1,685),'D = Isolated',GREY)
note(b,pts['Cache','Cache'],(1.35,46.7),'Cache × Cache',ORANGE)
note(b,pts['Cache','Dynamic'],(1.33,58.5),'Cache × Dynamic')
note(b,pts['PD','Cache'],(3.11,49.3),'PD × Cache',ORANGE)
note(b,pts['Batch','Cache'],(3.91,45.5),'Batch × Cache',ORANGE)
note(b,pts['Dynamic','Cache'],(4.14,38.65),'Dynamic / Fixed × Cache',ORANGE)
fig.savefig(ROOT/'pareto.png',dpi=600)
fig.savefig(ROOT/'pareto.pdf',metadata={'CreationDate':None,'ModDate':None})
plt.close(fig)
print('Pareto',sorted(front),'Exceeding budget',len(over))

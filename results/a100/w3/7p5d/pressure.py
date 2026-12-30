"""Paired D pressure by routing policy under the same Cache prefill policy."""
import math
import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager, pyplot as plt
from matplotlib.lines import Line2D
from comparison import HERE, D, LIMIT, pair_data

INK,BLUE,ORANGE,GREY='#15191d','#174d78','#bf4109','#606b74'
names={f.name for f in font_manager.fontManager.ttflist}
font=next(x for x in ('Times New Roman','Liberation Serif','DejaVu Serif') if x in names)
plt.rcParams.update({'font.family':font, 'font.size':9, 'pdf.fonttype':42, 'axes.linewidth':.6,
                     'text.color':INK,'axes.labelcolor':INK,'axes.edgecolor':INK,
                     'xtick.color':INK,'ytick.color':INK})
old,cur,_=pair_data()
fig=plt.figure(figsize=(7,3.6))
fig.text(.032,.94,'Cache prefill',fontsize=11.3,weight='bold',va='center')
handles=[Line2D([],[],color=color,marker=marker,ls='none',markersize=5.7,
                markeredgecolor='white',markeredgewidth=.45,label=label)
         for color,marker,label in [(BLUE,'o','6P + 6D'),(ORANGE,'^','7P + 5D')]]
handles.append(Line2D([],[],color=GREY,ls='--',lw=.8,label='GPU KV limit'))
fig.legend(handles=handles,loc='center right',bbox_to_anchor=(.985,.94),frameon=False,ncol=3,
           handlelength=1.25,handletextpad=.42,columnspacing=1.6,fontsize=9.2)
for i,(m,title) in enumerate([('bs','(a)  Mean decode batch size'),('slot_pct','(b)  Slot occupancy (%)'),
                              ('d_max','(c)  Peak KV (1,000 tokens)')]):
    scale=1000 if m=='d_max' else 1
    vals=[[a['Cache',d][m]/scale for d in D] for a in (old,cur)]
    numbers=vals[0]+vals[1]
    if m=='bs':
        tick=.5
    elif m=='slot_pct':
        tick=1
    else:
        tick=50
    low=tick*math.floor(min(numbers)/tick)
    high=tick*math.ceil(max(numbers)/tick)
    ticks=[low+j*tick for j in range(round((high-low)/tick)+1)]
    if len(ticks)>6: ticks=ticks[::2]
    ax=fig.add_axes([.136+i*.29,.184,.245,.606])
    ax.set_xlim(low-.18*tick,high+.18*tick)
    ax.set_ylim(7.6,-.6)
    ax.set_xticks(ticks,labels=[f'{v:g}' for v in ticks])
    ax.set_yticks(range(8),labels=D if i==0 else ['']*8)
    ax.tick_params(axis='y',length=0,pad=7)
    ax.tick_params(axis='x',length=2.6,width=.55,pad=3,labelsize=8.3)
    ax.spines[['left','right','top']].set_visible(False)
    ax.set_title(title,fontsize=9.5,pad=7)
    ax.grid(axis='y',linewidth=.4,color='#dfe5e9',zorder=0)
    if m=='d_max':
        ax.axvline(LIMIT/1000,color=GREY,lw=.8,linestyle='--',zorder=1)
    for j,(a,b) in enumerate(zip(*vals)):
        ax.plot([a,b],[j,j],color='#778b98',lw=1.1,zorder=2)
    for x,c,mk in zip(vals,[BLUE,ORANGE],['o','^']):
        ax.scatter(x,range(8),marker=mk,color=c,s=27 if mk=='o' else 33,edgecolors='white',linewidths=.55,zorder=3)
fig.text(.032,.824,'Decode',fontsize=9.6,weight='bold',va='center')
fig.add_artist(Line2D([.03,.975],[.096,.096],transform=fig.transFigure,color='#83919b',lw=.43))
fig.text(.03,.044,'W3   ·   Qwen-Plus B   ·   35% of original arrival rate',fontsize=8.5,color=GREY,va='center')
fig.text(.975,.044,'96 simulated A100 GPUs   ·   TP8   ·   10 seeds',ha='right',fontsize=8.5,color=GREY,va='center')
fig.savefig(HERE/'pressure.png',dpi=600)
fig.savefig(HERE/'pressure.pdf',metadata={'CreationDate':None,'ModDate':None})
plt.close(fig)

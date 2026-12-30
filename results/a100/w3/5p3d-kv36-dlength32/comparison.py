"""Paired Decode Length comparison, using the same policy order as the 8 by 8 figure."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, font_manager
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D
from plot_matrices import P,OUT,INK,ORANGE,GRAY,FONT
BLUE='#154d77'
with (OUT/'length_change.csv').open(encoding='utf-8-sig') as f:
    rows={r['P']:r for r in csv.DictReader(f)}
with (OUT/'summary.csv').open(encoding='utf-8-sig') as f:
    current={r['P']:r for r in csv.DictReader(f) if r['D']=='Length'}
assert set(rows)==set(P)==set(current)
for p in P:
    assert float(rows[p]['new_p99_ms'])==float(current[p]['p99_ms'])
    assert int(rows[p]['new_kv_over'])==int(current[p]['kv_over'])
fig=plt.figure(figsize=(7.25,3.96))
ax=fig.add_axes((.123,.19,.43,.61))
ax.spines[['top','right','left']].set_visible(False)
ax.set_ylim(7.55,-.55)
ax.set_yticks(range(8),P)
ax.tick_params(axis='y',length=0,labelsize=9.8,pad=5)
ax.tick_params(axis='x',length=2.5,labelsize=9)
ax.set_xlabel('P99 TPOT (ms/token)',fontsize=10.1)
ax.xaxis.set_major_locator(MaxNLocator(5))
ax.grid(axis='x',color='#dee5e9',lw=.5)
cols=[.613,.705,.808,.936]
for j,label in enumerate(('24K','32K','Change','KV overruns')):
    fig.text(cols[j],.822,label,ha='center',fontsize=9.3,weight='bold',color=[BLUE,ORANGE,INK,INK][j])
fig.text(.017,.822,'Prefill',ha='left',fontsize=9.3,weight='bold')
fig.text(.023,.938,'W3   ·   Decode Length by prefill policy',fontsize=12.4,weight='bold')
fig.legend(handles=[Line2D([0],[0],marker='o',color=BLUE,ls='none',markersize=5.4,label='24K, 100% extension'),
                    Line2D([0],[0],marker='D',color=ORANGE,ls='none',markersize=5,label='32K, 0% extension')],
           ncol=2,loc='upper right',bbox_to_anchor=(.994,.994),frameon=False,fontsize=9.3,handletextpad=.45,columnspacing=.9,handlelength=.9)
for i,p in enumerate(P):
    r=rows[p]
    a,b=float(r['old_p99_ms']),float(r['new_p99_ms'])
    ax.plot([a,b],[i,i],c='#a1b3be',lw=1.7,zorder=1)
    ax.scatter([a],[i],color=BLUE,marker='o',s=29,zorder=3)
    ax.scatter([b],[i],color=ORANGE,marker='D',s=25,zorder=4)
    y=.19+.61*(7.55-i)/8.1
    for j,txt in enumerate([f'{a:.2f}',f'{b:.2f}',f'{100*(b/a-1):+.1f}%',r['old_kv_over']+' → '+r['new_kv_over']]):
        fig.text(cols[j],y,txt,fontsize=9.35,ha='center',va='center',color=[BLUE,ORANGE,INK,INK][j])
fig.text(.016,.032,'5P + 3D   ·   A100 simulation   ·   36% sample',color=GRAY,fontsize=8.8)
fig.text(.981,.032,'KV overruns count runs above 322,816 tokens out of 100.',ha='right',fontsize=8.8,color=GRAY)
fig.savefig(OUT/'comparison.png',dpi=600)
fig.savefig(OUT/'comparison.pdf',metadata={'CreationDate':None,'ModDate':None})
plt.close(fig)

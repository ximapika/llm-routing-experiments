"""Compare prefix opportunity with engine-level reuse under Cache × Cache."""
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from statistics import fmean
from analyze import ROOT, rows, baselines, read_audit, SAMPLES, SPLITS
from plot_matrices import INK, RULE, ORANGE, GRAY
BLUE='#174d78'

def panel(ax, xs, data, ref, labels, title, yname, xlim):
    for s in SAMPLES:
        for start in range(0,len(xs),2):
            ax.plot(xs[start:start+2],[series[s] for series in data[start:start+2]],lw=.62,color='#adbfc9',zorder=1)
    for x,y,q in zip(xs,data,ref):
        m=fmean(y)
        ax.scatter([x]*len(y),y,s=17,color=BLUE,edgecolor='white',lw=.45,zorder=3)
        ax.plot([x-.1,x+.1],[q,q],color=INK,lw=1.35,zorder=4)
        ax.scatter([x],[m],s=38,marker='D',color=ORANGE,edgecolor='white',lw=.6,zorder=5)
        ax.annotate(f'{m:.2f}',(x,max(y)),xytext=(-5 if max(y)<q-4 else 0,7),textcoords='offset points',
                    color=ORANGE,fontsize=9.7,fontweight='bold',ha='center',va='bottom')
    ax.set_title(title,fontsize=11.5,pad=8)
    ax.set_xlim(*xlim)
    ax.set_xticks(xs,labels,fontsize=9.5)
    ax.set_ylabel(yname,fontsize=10.5,labelpad=5)
    ax.spines[['top','right']].set_visible(False)
    ax.spines[['bottom','left']].set_linewidth(.65)
    ax.grid(axis='y',color=RULE,lw=.37,alpha=.45)
    ax.tick_params(axis='y',labelsize=9.5,length=3,width=.55)
    ax.tick_params(axis='x',length=0,pad=6)
    ax.set_axisbelow(True)

def main():
    a=read_audit()
    old=baselines()
    cache={(int(r['np']),int(r['sample'])):r for r in rows(ROOT/'by_sample.csv')
           if (r['P'],r['D'])==('Cache','Cache')}
    assert len(cache)==20 and all(r['seeds']==10 for r in cache.values())
    fig,(ax,bx)=plt.subplots(1,2,figsize=(7,3.38),gridspec_kw=dict(width_ratios=[.82,1.25]))
    fig.subplots_adjust(left=.083,right=.987,top=.779,bottom=.174,wspace=.32)
    data=[[r['potential_pct'] for r in a[k]] for k in ('controls','samples')]
    panel(ax,[0,1],data,[a['source']['potential_pct']]*2,
          ['Individual\nrequests','Prefix\ngroups'],'(a)  Before routing','Reusable input tokens (%)',(-.38,1.38))
    ax.text(.15,87.55, f"{a['source']['potential_pct']:.2f}", fontsize=9.1, ha='right', color=INK)
    ax.set_ylim(70,92)
    ax.set_yticks([70,75,80,85,90])
    keys=[(np,k) for k in ('p_hit_pct','d_hit_pct') for np,nd in SPLITS]
    data=[[cache[np,s][k] for s in SAMPLES] for np,k in keys]
    ref=[old[np,'Cache','Cache'][k] for np,k in keys]
    panel(bx,[0,1,2.4,3.4],data,ref,['6P + 6D','7P + 5D']*2,
          '(b)  Prefix sampling with Cache × Cache','Simulated KV reuse (%)',(-.55,3.95))
    bx.set_ylim(min(81,int(min(map(min,data)))-.2),max(89,int(max(map(max,data)))+2.1))
    bx.axvline(1.7,ls=(0,(3,3)),lw=.6,color=RULE)
    for x,txt in ((.5,'Prefill'),(2.9,'Decode')):
        bx.text(x,-.147,txt,ha='center',va='top',transform=bx.get_xaxis_transform(),fontsize=10,fontweight='bold')
    fig.legend([Line2D([],[],lw=0,marker='o',color=BLUE,ms=5),
                Line2D([],[],lw=0,marker='D',color=ORANGE,ms=5.6),
                Line2D([],[],lw=1.35,color=INK)],['Trace sample','Mean of 10 samples','Full trace reference'],
                loc='upper center',bbox_to_anchor=(.52,1),fontsize=10,ncol=3,frameon=False,
                columnspacing=2.4,handlelength=1.45,handletextpad=.5)
    fig.savefig(ROOT/'sampling.png',dpi=600)
    fig.savefig(ROOT/'sampling.pdf',metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)
if __name__=='__main__':main()

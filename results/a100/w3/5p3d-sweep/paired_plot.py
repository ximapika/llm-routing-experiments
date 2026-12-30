"""Matched Cache and Dynamic, per-sample averages across the ten paired seeds."""
from analysis5 import *
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
from matplotlib.lines import Line2D
def main():
    fonts={f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams.update({'font.family':next(f for f in ('Times New Roman','Liberation Serif','DejaVu Serif') if f in fonts),'pdf.fonttype':42,'font.size':9,'axes.linewidth':.65})
    data={(r['pct'],r['P'],r['D'],r['sample']):r for r in rows(ROOT/'by_sample.csv')}
    levels=[25,30,35,36]
    blue,orange,ink='#174d78','#bf4109','#171b20'
    fig,axes=plt.subplots(1,len(levels),sharey=True,figsize=(7.5,3.13))
    fig.subplots_adjust(left=.088,right=.985,top=.767,bottom=.24,wspace=.12)
    vals=[]
    for t,ax in zip(levels,axes):
        a,b=[[data[t,'Cache',d,i] for i in SAMPLES] for d in ('Cache','Dynamic')]
        win=sum(x['p99_ms']>y['p99_ms'] for x,y in zip(a,b))
        for i,(x,y) in enumerate(zip(a,b)):
            v=x['p99_ms'],y['p99_ms']
            vals.extend(v)
            ax.plot([0,1],v,lw=.76,marker='o',ms=3.45,mec='white',mew=.38,color=blue,alpha=.66,zorder=2)
        means=[fmean(r['p99_ms'] for r in g) for g in (a,b)]
        ax.plot([0,1],means,marker='D',ms=5.3,mec='white',mew=.5,lw=1.45,color=orange,zorder=3)
        ax.set_xlim(-.48,1.48)
        for j,v in enumerate(means):
            ax.annotate(f'{v:.1f}',(j,v),xytext=((6 if j else -6),0),textcoords='offset points',
                        ha='left' if j else 'right',va='center',fontsize=8.6,fontweight='bold',color=orange)
        ax.set_title(f'{t}% sampled',fontsize=10.2,pad=6)
        ax.set_xticks([0,1],[name+('†' if any(r['kv_over'] for r in g) else '') for name,g in zip(('Cache','Dynamic'),(a,b))])
        ax.set_xlabel(f'Dynamic wins {win}/10',fontsize=9.1,labelpad=5)
        ax.set_axisbelow(True)
        ax.spines[['right','top','left']].set_visible(False)
        ax.tick_params(length=0,pad=3)
        ax.grid(axis='y',lw=.43,color='#d6e0e5')
    axes[0].set_ylabel('P99 TPOT (ms/token)',fontsize=10,labelpad=4)
    axes[0].set_ylim(5*math.floor((min(vals)-3)/5),5*math.ceil((max(vals)+1)/5))
    fig.legend(handles=[Line2D([],[],lw=.85,marker='o',ms=4,color=blue,label='Trace sample, 10 routing seeds'),Line2D([],[],lw=1.45,marker='D',ms=5.2,color=orange,label='Mean over 10 samples')],loc='upper center',bbox_to_anchor=(.525,1.01),ncol=2,fontsize=9.6,frameon=False)
    fig.text(.52,.025,'W3   ·   5P + 3D   ·   A100 TP8   ·   Cache prefill   ·   † GPU KV limit exceeded in at least one run',ha='center',va='bottom',fontsize=8.4,color='#394957')
    fig.savefig(ROOT/'paired.png',dpi=600)
    fig.savefig(ROOT/'paired.pdf',metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)
if __name__=='__main__':main()

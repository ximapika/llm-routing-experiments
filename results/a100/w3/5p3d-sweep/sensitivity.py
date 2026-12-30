"""Decompose the mean TPOT of each run's slowest 1%, using the same slow set for all components."""
from analysis5 import *
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, font_manager
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

def main():
    data={(r['pct'],r['P'],r['D']):r for r in rows(ROOT/'summary.csv')}
    prior=list(rows(ROOT/'same35.csv'))
    fam={f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams.update({'font.family':next(x for x in ('Times New Roman','Liberation Serif','DejaVu Serif') if x in fam),'pdf.fonttype':42,'axes.linewidth':.65,'font.size':9})
    blue,red,green,ink='#174d78','#bf4109','#168171','#182027'
    fig,axes=plt.subplots(1,2,figsize=(7.4,3.60))
    fig.subplots_adjust(left=.085,right=.975,bottom=.304,top=.768,wspace=.305)
    cds=['Cache','Dynamic','Length']
    metrics=['worst1_pure','worst1_handoff','worst1_wait']
    records=[]
    for p,ax,letter in zip(('Cache','PD'),axes,'ab'):
        ticks=[]; names=[]
        for j,(np,nd) in enumerate([(6,6),(7,5),(5,3)]):
            for i,d in enumerate(cds):
                r=next(z for z in prior if z['np']==np and z['P']==p and z['D']==d)
                if np==5:
                    assert math.isclose(r['p99_ms'],data[35,p,d]['p99_ms'])
                t=3.7*j+i
                base=0
                for k,c in zip(metrics,(blue,green,red)):
                    ax.bar(t,r[k],.8,bottom=base,color=c)
                    base+=r[k]
                records.append((p,d,np,nd,base,r['kv_over'],r['p99_ms']))
                ticks.append(t);names.append(d)
                ax.text(t,base+2.2,f'{base:.0f}'+('†' if r['kv_over'] else ''),fontsize=8.3,color=ink,ha='center')
            ax.text(3.7*j+1,-.285,f'{np}P + {nd}D',fontsize=9.35,ha='center',fontweight='bold',transform=ax.get_xaxis_transform())
        ax.set_xticks(ticks,names,fontsize=8.1,rotation=42,ha='right',rotation_mode='anchor')
        ax.set_ylabel('Mean TPOT in slowest 1% (ms/token)',fontsize=9.1)
        ax.set_xlim(-.68,10.08)
        ax.tick_params(length=0,pad=3)
        ax.spines[['right','top','left']].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#d8dfe4',lw=.45)
        ax.set_title(f'({letter})  {p} prefill',fontsize=10.8,pad=6)
    y=math.ceil(max(r[4] for r in records)*1.17/10)*10
    for ax in axes:
        ax.set_ylim(0,y)
        ax.set_yticks(range(0,y+1,20 if y<=140 else 40))
    fig.legend(handles=[Patch(facecolor=c,label=t) for c,t in zip((blue,green,red),('Decode execution','KV handoff','Admission wait'))],ncol=3,loc='upper center',bbox_to_anchor=(.51,.998),frameon=False,fontsize=10)
    fig.text(.5,.016,'W3   ·   Qwen-Plus B   ·   A100 TP8   ·   35% sampled   ·   100 runs per bar'+('   ·   † GPU KV limit exceeded in at least one run' if any(r[5] for r in records) else ''),ha='center',fontsize=8.2,color='#394957')
    fig.savefig(ROOT/'tail.png',dpi=600)
    fig.savefig(ROOT/'tail.pdf',metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)
if __name__=='__main__':main()

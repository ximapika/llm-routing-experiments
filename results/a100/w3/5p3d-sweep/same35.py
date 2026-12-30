"""Study the *same* 35% masks and seed pairs across three resource allocations."""
from analysis5 import *
from collections import defaultdict

def old_dir():
    for folder in (ROOT.parent/'kv35',ROOT.parent/'a100-w3-plusB-kv35-20261230'):
        if (folder/'runs.csv').is_file():
            return folder
    raise FileNotFoundError('Expected the 35% reference directory')

def comparison():
    ref=old_dir()
    audit=json.loads((ROOT/'sampling.json').read_text())
    assert json.loads((ref/'sampling.json').read_text())['samples']==audit['samples']['35']
    assert json.loads((ref/'source.json').read_text())==json.loads((ROOT/'source.json').read_text())
    data={}
    for row in rows(ref/'runs.csv'):
        if row['P'] in P and row['D'] in D:
            data[row['np'],row['P'],row['D'],row['sample'],row['seed']]=row
    for r in rows(ROOT/'runs.csv'):
        if r['pct']!=35:continue
        k=(r['P'],r['D'],r['sample'],r['seed'])
        assert (5,*k) not in data
        data[(5,*k)]=r
        for np,nd in [(6,6),(7,5)]:
            a=data[(np,*k)]
            assert a['nd']==nd and all(a[j]==r[j] for j in ('n','n_d','input_tokens','d_tokens','d_input_tokens','sample_fraction','rate'))
    assert len(data)==3000
    fields=('p99_ms','ttft90','p_wait90','p_exec90','tpot_ms','mean_wait','d_wait_share','bs','slot_pct',
            'transfer_mean_ms','p_hit','d_hit','pure99','after99','worst1_wait','worst1_handoff','worst1_pure','joint_pct')
    for p,d in product(P,D):
        for np,nd in [(6,6),(7,5),(5,3)]:
            batch=[data[np,p,d,i,s] for i,s in product(SAMPLES,SEEDS)]
            mx=[max(r['p_peak'],r['d_peak']) for r in batch]
            summary=dict(P=p,D=d,np=np,nd=nd,gpus=8*(np+nd),pct=35,runs=len(batch),
                         kv_over=sum(v>LIMIT for v in mx),kv_max=int(max(mx)))
            for k in fields:
                summary[k]=fmean(r[k] for r in batch)
            yield summary
if __name__=='__main__':write('same35.csv',comparison())

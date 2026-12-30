"""Verify a complete W3 Qwen-Plus B matrix and aggregate paired request-percentile runs."""
import csv,hashlib,json,math
from pathlib import Path
from itertools import product
from statistics import fmean
from plan import P,D,SEEDS,SAMPLES,SPLITS,tasks
ROOT=Path(__file__).resolve().parent
LIMIT=322816

MATRICES={
 'p_hit_pct':'Prefill KV reuse (%)','d_hit_pct':'Decode KV reuse (%)','transfer_mean_ms':'Mean KV transfer (ms)',
 'kv_over':'Runs with active or reserved KV above GPU limit','d_max':'D peak active and reserved KV (tokens)',
 'p_max':'P peak active and reserved KV (tokens)',
 'tpot90':'TPOT P90 (ms/token)','tpot_ms':'TPOT P95 (ms/token)','p99_ms':'TPOT P99 (ms/token)',
 'p50_ms':'TPOT P50 (ms/token)','pure_ms':'Pure Decode P95 (ms/token)','pure99':'Pure Decode P99 (ms/token)',
 'after95':'Post-admission P95 (ms/token)','after99':'Post-admission P99 (ms/token)',
 'wait_per_tok95':'Wait per token P95 (ms/token)','wait_per_tok99':'Wait per token P99 (ms/token)',
 'mean_wait':'D mean wait (ms/request)','room_wait':'Mean D wait with unoccupied slots (ms/request)',
 'wait_ms':'D admission wait P95 (ms/request)','slot_pct':'D slots occupied (%)','bs':'D effective batch size (requests)',
 'gap':'D slot gap (requests)','gt100_pct':'TPOT > 100 ms/token (%)','gt300_pct':'TPOT > 300 ms/token (%)',
 'ttft90':'TTFT P90 (s)','ttft_s':'TTFT P95 (s)','ttft99':'TTFT P99 (s)',
 'p_wait90':'P queue time P90 (s)','p_exec90':'P execution time P90 (s)',
 'e2e_s':'Completion P95 (s)','ontime_pct':'Scored arrivals finished by window end (%)',
 'joint_pct':'TTFT <= 2 s and TPOT <= 100 ms/token (%)','kv_max':'Maximum active and reserved KV (tokens)',
 'o64_p95':'TPOT P95 for output 2–64 (ms/token)','o64_p99':'TPOT P99 for output 2–64 (ms/token)',
 'o256_p95':'TPOT P95 for output 65–256 (ms/token)','olong_p95':'TPOT P95 for output >256 (ms/token)',
 'worst1_wait':'Mean wait contribution for slowest 1% (ms/token)',
 'worst1_handoff':'Mean handoff contribution for slowest 1% (ms/token)',
 'worst1_pure':'Mean computation contribution for slowest 1% (ms/token)'}
def rows(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            assert None not in row and None not in row.values()
            yield {k:v if k in ('trace','P','D') else float(v) for k,v in row.items()}
def write(name,records):
    records=list(records)
    with (ROOT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)

def key(r):
    return tuple(r[k] for k in ('sample','seed','P','D','np','nd'))

def read_audit():
    a=json.loads((ROOT/'sampling.json').read_text())
    assert a['rate']==1 and a['fraction']==.35 and a['source']['total']==3199
    for mode in ('samples','controls'):
        assert len({s['sample_sha256'] for s in a[mode]})==len(SAMPLES)
        for i,s in enumerate(a[mode]):
            assert (s['sample'],s['warmup'],s['n'],s['total'])==(i,176,944,1120)
            assert (s['split_groups']==0)==(mode=='samples')
            assert math.isclose(100*s['potential_tokens']/s['scored_input'],s['potential_pct'])
    return a
def aggregation(p,d,g):
    result=dict(np=int(g[0]['np']),nd=int(g[0]['nd']),P=p,D=d,seeds=len(g),trace="plusB",
        samples=len(set(r['sample'] for r in g)),routing_seeds=len(SEEDS))
    for k in g[0]:
        if k not in ('trace','P','D','seed','sample','np','nd'):
            result[k]=fmean(r[k] for r in g)
    result.update(kv_max=int(max(max(r['p_peak'],r['d_peak']) for r in g)),
       kv_over=sum(max(r['p_peak'],r['d_peak'])>LIMIT for r in g),
       p_max=int(max(r['p_peak'] for r in g)),d_max=int(max(r['d_peak'] for r in g)),
       d_bound=int(max(r['d_upper_bound'] for r in g)),p99_min=min(r['p99_ms'] for r in g),
       p99_max=max(r['p99_ms'] for r in g),p99_under100_runs=sum(r['p99_ms']<=100 for r in g),
       ontime_pct=100*result['ontime_share'],min_ontime_pct=100*min(r['ontime_share'] for r in g),
       delay_pct=100*result['d_wait_share'],max_ttft90=max(r['ttft90'] for r in g),
       multi_pct=fmean(100*r['p_multi']/r['p_steps'] for r in g),
       p_hit_pct=100*result['p_hit'],d_hit_pct=100*result['d_hit'],
       p_over=sum(r['p_peak']>LIMIT for r in g),d_over=sum(r['d_peak']>LIMIT for r in g))
    for t in (100,200,300):
        result[f'gt{t}_pct']=fmean(100*r[f'gt{t}_n']/r['n_d'] for r in g)
    result['warning']=int(result['kv_over']>0)
    return result

def baselines():
    # Separate packages support offline verification from the public result directory.
    folders=[ROOT.parent,ROOT.parent/'7p5d']
    if not (folders[0]/'summary.csv').is_file():
        folders=[ROOT.parent/('a100-w3-plusB-20261230'+suffix) for suffix in ('','-7p5d')]
    old={}
    for (np,nd),folder in zip(SPLITS,folders):
        assert json.loads((ROOT/'source.json').read_text())==json.loads((folder/'source.json').read_text())
        for r in rows(folder/'summary.csv'):
            assert (r['np'],r['nd'],r['pct'],r['n'],r['seeds'])==(np,nd,35,2696,10)
            old[np,r['P'],r['D']]=r
    assert len(old)==128
    return old

def compare(idx,stats,old,sub):
    for p,d in product(P,D):
        row=dict(P=p,D=d)
        for k in ('ttft90','p99_ms','p_hit_pct','d_hit_pct','transfer_mean_ms','bs','slot_pct',
                  'mean_wait','delay_pct','pure99','joint_pct','kv_max','kv_over'):
            a,b=[stats[np,p,d][k] for np,nd in SPLITS]
            for np,nd in SPLITS:
                tag=f'{np}p{nd}d'
                row[f'{tag}_sample_{k}']=stats[np,p,d][k]
                row[f'{tag}_speed_{k}']=old[np,p,d][k]
            row[f'delta_7p_minus_6p_{k}']=b-a
            if k in ('ttft90','p99_ms','bs','mean_wait','pure99'):
                delta=[idx[i,s,p,d,7,5][k]-idx[i,s,p,d,6,6][k] for i,s in product(SAMPLES,SEEDS)]
                assert math.isclose(fmean(delta),b-a,abs_tol=1e-7)
                row[k+'_lower_runs_7p']=sum(x<0 for x in delta)
                row[k+'_higher_runs_7p']=sum(x>0 for x in delta)
                row[k+'_lower_samples_7p']=sum(sub[7,p,d,i][k]<sub[6,p,d,i][k] for i in SAMPLES)
        yield row

def main():
    audit=read_audit()
    a=list(rows(ROOT/'runs.csv'))
    idx={key(r):r for r in a}
    assert len(a)==len(idx)==12800 and set(idx)==set(tasks())
    for r in a:
        info=audit['samples'][int(r['sample'])]
        assert r['trace']=='plusB' and r['rate']==1 and r['sample_fraction']==.35
        assert all(v>=0 and math.isfinite(v) for v in r.values() if isinstance(v,float))
        assert all(r[k]==info[k] for k in ('n','n_d','d_tokens','d_input_tokens'))
        assert r['input_tokens']==info['scored_input']
        for side,field in [('p','input_tokens'),('d','d_input_tokens')]:
            assert math.isclose(r[side+'_hit'],r[side+'_reuse_tokens']/r[field])
        assert math.isclose(r['transfer_mean_ms'],(r['d_input_tokens']-r['d_reuse_tokens'])/r['n_d']*(94*128*2*2*8)*8/200e6,abs_tol=1e-6)
        for col in ('P','D'):
            if r[col]=='Fixed':
                other=idx[key(dict(r,**{col:'Dynamic'}))]
                assert all(r[f]==other[f] for f in r if f!=col)
    old=baselines()
    summary,sub={},{}
    for (np,nd),p,d in product(SPLITS,P,D):
        group=[]
        for i in SAMPLES:
            g=[idx[i,s,p,d,np,nd] for s in SEEDS]
            sub[np,p,d,i]=dict(sample=i,**aggregation(p,d,g))
            group.extend(g)
        r=summary[np,p,d]=aggregation(p,d,group)
        for k in ('ttft90','p99_ms','p_hit_pct','d_hit_pct','bs','slot_pct'):
            vals=[sub[np,p,d,i][k] for i in SAMPLES]
            r[k+'_sample_min']=min(vals)
            r[k+'_sample_max']=max(vals)
        r['samples_over']=sum(sub[np,p,d,i]['kv_over']>0 for i in SAMPLES)
    write('summary.csv',summary.values())
    write('by_sample.csv',sub.values())
    write('comparison.csv',compare(idx,summary,old,sub))
    write('matrices.csv',(dict(np=np,nd=nd,metric=k,label=title,P=p,
         **{d:summary[np,p,d][k] for d in D}) for np,nd in SPLITS for k,title in MATRICES.items() for p in P))
    for np,nd in SPLITS:
        g=[r for r in summary.values() if r['np']==np]
        clean=[r for r in g if not r['kv_over']]
        print(np,nd,'clean',len(clean),'total',len(g))
        for k in ('ttft90','p99_ms'):
            for subset in (g,clean):
                best=min(r[k] for r in subset)
                print(k,best,[(r['P'],r['D']) for r in subset if r[k]==best])
        print('Cache × Cache',[(k,round(summary[np,'Cache','Cache'][k],4)) for k in
            ('ttft90','p99_ms','p_hit_pct','d_hit_pct','kv_over','kv_max','p_max','d_max','bs','mean_wait')])
    print('Validated 12,800 runs and exported',len(MATRICES)*2,'matrices')

if __name__=='__main__':main()

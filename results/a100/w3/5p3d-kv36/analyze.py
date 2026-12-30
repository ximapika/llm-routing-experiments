"""Verify a complete W3 Qwen-Plus B matrix and aggregate paired request-percentile runs."""
import csv,hashlib,json,math,gzip
from pathlib import Path
from itertools import product
from statistics import fmean
from plan import P,D,SEEDS,SAMPLES,RATES,masks,tasks
ROOT=Path(__file__).resolve().parent
LIMIT=322816

MATRICES={
 'p_hit_pct':'Prefill KV reuse (%)','d_hit_pct':'Decode KV reuse (%)','transfer_mean_ms':'Mean KV transfer (ms)',
 'd_wait99':'D admission delay P99 (ms/request)', 'delay_pct':'D wait probability (%)',
 'ttft_over10_pct':'TTFT above ten seconds (%)','handoff99':'Cross-stage handoff P99 (ms/token)',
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
    path=Path(path)
    if path.is_file():
        stream=path.open(encoding='utf-8-sig',newline='')
    else:
        stream=gzip.open(str(path)+'.gz','rt',encoding='utf-8-sig',newline='')
    with stream as f:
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
    return tuple(r[k] for k in ('pct','sample','seed','P','D','np','nd'))

def aggregation(p,d,g):
    result=dict(pct=int(g[0]['pct']),np=int(g[0]['np']),nd=int(g[0]['nd']),P=p,D=d,seeds=len(g),trace="plusB",
        samples=len(set(r['sample'] for r in g)),routing_seeds=len(SEEDS))
    for k in g[0]:
        if k not in ('trace','P','D','seed','sample','pct','np','nd'):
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
    result["queue_peak_max"]=int(max(r["peak_wait"] for r in g))
    result["queue16_runs"]=sum(r["peak_wait"]>=16 for r in g)
    result['ttft_over10_pct']=fmean(100*r['p_slow_n']/r['n'] for r in g)
    result['kv_margin']=LIMIT-result['kv_max']
    result['excess_peak']=max(0,-result['kv_margin'])
    result['kv_over_pct']=100*result['kv_over']/len(g)
    return result

def validate(r,info):
    assert all(math.isfinite(val) and val>=0 for val in r.values() if isinstance(val,float)),key(r)
    assert r['n']==info['n'] and (r['np'],r['nd'])==(5,3) and r['gbit']==200 and r['limit']==LIMIT
    assert math.isclose(r['rps'],r['n']/480) and math.isclose(r['d_tok_s'],info['d_tokens']/480)
    assert r['steps']==r['p_steps']+r['d_steps'] and 0<=r['p_multi']<=r['p_steps'] and 1<=r['max_p_batch']<=4
    assert r['rate']==1 and r['sample_fraction']==r['pct']/100 and r['reuse']==1
    assert 0<r['p_hit']<1 and 0<r['d_hit']<=1 and r['trace']=='plusB'
    assert r['p_hit']==r['p_reuse_tokens']/info['scored_input']
    assert r['d_hit']==r['d_reuse_tokens']/r['d_input_tokens']
    assert math.isclose(r['transfer_mean_ms'],(r['d_input_tokens']-r['d_reuse_tokens'])/r['n_d']*(94*128*2*2*8)*8/200e6,abs_tol=1e-6)
    assert r['input_tokens']==info['scored_input']
    for k in ('n','n_d','d_input_tokens','d_tokens','sticky_keys','o10_count','o64_count','o256_count','olong_count'):
        assert r[k]==info[k]
    assert r['d_short_tpot95']==r['o64_p95'] and r['d_long_tpot95']==r['olong_p95']
    assert 0<r['bs']<=32 and 0<r['slot_pct']<=100.000001 and 0<=r['ontime_share']<=1
    assert 0<=r['room_wait']<=r['mean_wait']+1e-5 and r['room_pct']<=100.00001
    assert 0<r['d_peak']<=r['d_upper_bound'] and r['p_peak']>0
    assert r['ttft90']<=r['ttft_s']<=r['ttft99'] and r['p50_ms']<=r['tpot90']<=r['tpot_ms']<=r['p99_ms']
    assert r['pure_ms']<=r['after95']<=r['tpot_ms'] and r['pure99']<=r['after99']<=r['p99_ms']
    assert (r['p99_ms']<=100)==(r['gt100_n']<=r['n_d']-math.ceil(.99*r['n_d']))
    assert r['gt300_n']<=r['gt200_n']<=r['gt100_n']<=r['n_d']
    assert math.isclose(r['worst1_total'],sum(r['worst1_'+k] for k in ('pure','wait','handoff')),rel_tol=1e-10)
    assert 0<=r['joint_pct']<=r['ttft_2s']+1e-8

    assert math.isclose(r['d_wait_n']/r['n_d'],r['d_wait_share'])
    assert r['o64_count']+r['o256_count']+r['olong_count']==r['n_d']
    assert 0<=r['p_slow_n']<=r['n']
    assert r['p_peak']%16==r['d_peak']%16==0

def audit_input():
    audit=json.loads((ROOT/'sampling.json').read_text())
    assert audit['rate']==1 and audit['source']['total']==3199
    assert audit['source']['n']==2696 and audit['source']['warmup']==503
    assert len(audit['samples']['36'])==10
    assert all((m['total'],m['warmup'],m['n'])==(1152,181,971) for m in audit['samples']['36'])
    assert (audit['groups'],audit['shared_groups'],audit['crossing'])==(1643,198,39)
    assert set(map(int,audit['samples']))==set(RATES)
    data={}
    for pct in RATES:
        meta=audit['samples'][str(pct)]
        assert len(meta)==len(masks(pct))
        for i,r in enumerate(meta):
            assert r['sample']==i and r['split_groups']==0
            assert (r['warmup'],r['total'])==(round(503*(pct/100)),round(3199*(pct/100)))
            assert r['warmup']+r['n']==r['total']==sum(r['minute_counts'])
            assert math.isclose(r['potential_pct'],100*r['potential_tokens']/r['scored_input'])
            if pct==100:
                assert all(r[k]==v for k,v in audit['source'].items())
            data[pct,i]=r
    assert len(data)==len({r['sample_sha256'] for r in data.values()})
    return data

def traffic(data):
    for pct in RATES:
        g=[data[pct,i] for i in masks(pct)]
        r=g[0]
        row=dict(pct=pct,samples=len(g),total=r['total'],warmup=r['warmup'],n=r['n'],rps=r['n']/480)
        for k in ('n_d','scored_input','d_tokens','short_n','long_n','potential_pct','sticky_keys'):
            a=[s[k] for s in g]
            row[k]=fmean(a)
            row[k+'_min']=min(a)
            row[k+'_max']=max(a)
        row['d_tok_s']=row['d_tokens']/480
        row['d_tok_s_per_engine']=row['d_tokens']/480/3
        row['short_pct']=100*row['short_n']/r['n']
        row['long_pct']=100*row['long_n']/r['n']
        yield row

def contrast(idx,stats,sub,pct,p,d,rp,rd):
    """Matched within the same ratio, sample and routing seed. Lower is better for latency."""
    x,y=stats[pct,p,d],stats[pct,rp,rd]
    n=len(masks(pct))
    out=dict(pct=pct,P=p,D=d,ref_P=rp,ref_D=rd,samples=n,runs=n*len(SEEDS),
             kv_over=x['kv_over'],ref_kv_over=y['kv_over'])
    # Diagnostic only. The main policy ranking always uses every run.
    safe=[]
    for i,seed in product(masks(pct),SEEDS):
        a,b=idx[pct,i,seed,p,d,5,3],idx[pct,i,seed,rp,rd,5,3]
        if max(a['p_peak'],a['d_peak'],b['p_peak'],b['d_peak'])<=LIMIT:
            safe.append((a,b))
    out['both_safe_n']=len(safe)
    for k in ('p99_ms','ttft90'):
        out['both_safe_'+k]=fmean(a[k] for a,b in safe) if safe else None
        out['both_safe_ref_'+k]=fmean(b[k] for a,b in safe) if safe else None
        out['both_safe_'+k+'_reduction_pct']=100*(1-out['both_safe_'+k]/out['both_safe_ref_'+k]) if safe else None
    for k in ('p99_ms','tpot_ms','ttft90','e2e_s','pure99','mean_wait','transfer_mean_ms','bs','p_wait90','p_exec90'):
        paired=[idx[pct,i,s,p,d,5,3][k]-idx[pct,i,s,rp,rd,5,3][k] for i,s in product(masks(pct),SEEDS)]
        blocks=[sub[pct,p,d,i][k]-sub[pct,rp,rd,i][k] for i in masks(pct)]
        assert math.isclose(fmean(paired),x[k]-y[k],abs_tol=1e-7)
        assert math.isclose(fmean(blocks),x[k]-y[k],abs_tol=1e-7)
        out[k]=x[k]
        out['ref_'+k]=y[k]
        out[k+'_reduction_pct']=100*(1-x[k]/y[k]) if y[k] else None
        out[k+'_lower_runs']=sum(z<0 for z in paired)
        out[k+'_lower_samples']=sum(z<0 for z in blocks)
        out[k+'_avg_delta']=fmean(paired)
        out[k+'_min_sample_delta']=min(blocks)
        out[k+'_max_sample_delta']=max(blocks)
    return out

def verify_all(idx):
    """Fixed and Dynamic are expected to agree exactly in this configuration."""
    for r in idx.values():
        for side in ('P','D'):
            if r[side]=='Fixed':
                other=idx[key(dict(r,**{side:'Dynamic'}))]
                diff=[k for k in r if k!=side and r[k]!=other[k]]
                assert not diff,(key(r),diff)
        if r['D']=='Batch':
            assert r['bs']<=4 and r['bs32']==r['full_pct']==0 and r['slot_pct']<=12.500001
    print("Verified Fixed / Dynamic equivalence for both stages.")

def repeated_measurements():
    """Optional comparison to the previous sweep, keyed by exact sample and routing seed."""
    old=next(d for d in [ROOT.parent/'5p3d-sweep',ROOT.parent/'a100-w3-plusB-5p3d-sweep-20261230'] if (d/'sampling.json').is_file())
    prev=json.loads((old/'sampling.json').read_text())
    this=json.loads((ROOT/'sampling.json').read_text())
    assert prev['source']==this['source'] and prev['samples']['36']==this['samples']['36']
    before={key(r):r for r in rows(old/'runs.csv') if r['pct']==36}
    after={key(r):r for r in rows(ROOT/'runs.csv')}
    assert len(before)==1000 and set(before)<=set(after)
    fields=list(next(iter(before.values())))
    assert set(fields)<=set(next(iter(after.values())))
    pairs=[]
    for p,d in product(('Cache','PD'),('Cache','Dynamic','Length','TPS','Sticky')):
        keys=[(36,i,s,p,d,5,3) for i,s in product(SAMPLES,SEEDS)]
        diffs=[(k,f) for k in keys for f in fields if before[k][f]!=after[k][f]]
        assert not diffs,diffs[:3]
        pairs.append(dict(P=p,D=d,replays=len(keys),fields=len(fields),differences=len(diffs),
          p99_ms=fmean(after[k]['p99_ms'] for k in keys),ttft90=fmean(after[k]['ttft90'] for k in keys)))
    write('repeat_check.csv',pairs)
    print('Repeated observations agree:',len(before),'observations ×',len(fields),'fields')

def main():
    data=audit_input()
    raw=list(rows(ROOT/'runs.csv'))
    idx={key(r):r for r in raw}
    assert len(idx)==len(raw)==len(tasks()) and set(idx)==set(tasks())
    for r in raw: validate(r,data[r['pct'],r['sample']])
    verify_all(idx)
    stats,sub={},{}
    for pct,p,d in product(RATES,P,D):
        group=[]
        for i in masks(pct):
            g=[idx[pct,i,s,p,d,5,3] for s in SEEDS]
            sub[pct,p,d,i]=dict(sample=i,**aggregation(p,d,g))
            group.extend(g)
        x=stats[pct,p,d]=aggregation(p,d,group)
        for k in ('p99_ms','ttft90','tpot_ms','pure99','mean_wait','bs','p_hit','d_hit','slot_pct'):
            samples=[sub[pct,p,d,i][k] for i in masks(pct)]
            x[k+'_min_sample']=min(samples)
            x[k+'_max_sample']=max(samples)
        x['samples_over']=sum(sub[pct,p,d,i]['kv_over']>0 for i in masks(pct))
    write('summary.csv',stats.values())
    write('by_sample.csv',sub.values())
    write('traffic.csv',traffic(data))

    write('paired.csv',(contrast(idx,stats,sub,pct,p,d,rp,rd)
        for pct,p,d,rp,rd in product(RATES,P,D,P,D) if (p==rp) != (d==rd)))
    write('matrices.csv',(dict(metric=k,label=label,pct=pct,P=p,**{d:stats[pct,p,d][k] for d in D})
           for k,label in MATRICES.items() for pct,p in product(RATES,P)))
    print('Verified',len(data),'masks,',len(raw),'replays,',len(stats),'cells,',
          sum(not r['warning'] for r in stats.values()),'cells without GPU KV warnings.')
if __name__=='__main__':main()

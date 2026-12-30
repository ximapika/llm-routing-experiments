"""Compare complete, paired 6P+6D and 7P+5D replays. No timing model is needed."""
from pathlib import Path
import csv
from itertools import product
import json
import math
from statistics import fmean

HERE = Path(__file__).resolve().parent
BASE = HERE.parent if (HERE.parent/'runs.csv').is_file() else HERE.parent/'a100-w3-plusB-20261230'
P = ('PD','Dynamic','Fixed','Length','Cache','Sticky','Isolated','Batch')
D = ('Length','Cache','Dynamic','Fixed','TPS','Sticky','Isolated','Batch')
SEEDS = range(7,98,10)
LIMIT = 322816
FIXED = 'trace pct P D seed n n_d rps d_tok_s sticky_keys limit gbit reuse d_input_tokens o10_count o64_count o256_count olong_count'.split()
METRICS = ('ttft90 p_wait90 p_exec90 tpot90 tpot_ms p99_ms pure99 after99 bs bs32 slot_pct full_pct gap '
           'd_wait_share mean_wait wait_ms d_wait99 room_wait p_hit d_hit transfer_mean_ms transfer_ms '
           'gate_seen peak_wait ontime_share joint_pct p_peak d_peak worst1_wait worst1_handoff worst1_pure').split()

def load(path, mode):
    def read(name):
        with (path/name).open(encoding='utf-8-sig',newline='') as f:
            return [{k:v if k in ('trace','P','D') else float(v) for k,v in r.items()} for r in csv.DictReader(f)]
    raw=read('runs.csv')
    data=read('summary.csv')
    runs={(r['P'],r['D'],r['seed']):r for r in raw}
    cells={(r['P'],r['D']):r for r in data}
    assert len(raw)==640 and set(runs)==set(product(P,D,SEEDS))
    assert len(data)==64 and set(cells)==set(product(P,D))
    for k,r in cells.items():
        g=[runs[k+(s,)] for s in SEEDS]
        assert all((x['np'],x['nd'])==mode and x['limit']==LIMIT and x['n_d']==2678
                   and x['n']==2696 and x['trace']=='plusB' and x['pct']==35 for x in g)
        peaks=[max(x['p_peak'],x['d_peak']) for x in g]
        assert int(r['kv_max'])==max(peaks)
        assert int(r['kv_over'])==sum(t>LIMIT for t in peaks)
        for m in METRICS:
            assert math.isclose(r[m],fmean(x[m] for x in g),rel_tol=1e-12,abs_tol=1e-11),(k,m)
    return runs,cells

def delta_pct(a,b):
    return 100*(b/a-1) if a else None

def pair_data():
    base,old=load(BASE,(6,6))
    new,cur=load(HERE,(7,5))
    assert (BASE/'source.json').read_bytes()==(HERE/'source.json').read_bytes()
    for k,v in base.items():
        assert all(v[field]==new[k][field] for field in FIXED),k
    if (HERE/'inputs.sha256').exists():
        for name in ('SOURCES.sha256','full.json','plan.py','tail_metrics.py','driver.py',
                     'w3_pack.py','w3_matrix.patch','launch.sh','matrix_plus.py'):
            assert (BASE/name).read_bytes()==(HERE/name).read_bytes(),name
    contrasts={}
    for p,d in product(P,D):
        k=p,d
        row={'P':p,'D':d,'seeds':10}
        for fld in ('kv_over','kv_max','d_max','p_max'):
            row[fld+'_6p6d'],row[fld+'_7p5d']=int(old[k][fld]),int(cur[k][fld])
        for m in METRICS:
            a,b=old[k][m],cur[k][m]
            differences=[new[p,d,s][m]-base[p,d,s][m] for s in SEEDS]
            assert math.isclose(fmean(differences),b-a,rel_tol=1e-10,abs_tol=1e-10)
            row[m+'_6p6d'],row[m+'_7p5d']=a,b
            row[m+'_delta']=b-a
            row[m+'_change_pct']=delta_pct(a,b)
            row[m+'_lower']=sum(x<0 for x in differences)
            row[m+'_equal']=sum(x==0 for x in differences)
        contrasts[k]=row
    return old,cur,contrasts

def front(cells):
    good={k:(v['ttft90'],v['p99_ms']) for k,v in cells.items() if not v['kv_over']}
    return sorted((k for k,(x,y) in good.items() if not any(a<=x and b<=y and (a<x or b<y)
                  for a,b in good.values())),key=good.get)

def export(contrasts):
    with (HERE/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(next(iter(contrasts.values()))))
        w.writeheader()
        w.writerows(contrasts.values())

if __name__=='__main__':
    old,cur,paired=pair_data()
    export(paired)
    print('Verified 640 matched trials. All input fields equal.')
    for data in (old,cur):
        print('Frontier',front(data), 'Exceeded:',sum(bool(v['kv_over']) for v in data.values()),'groups')
        print('Cache x Cache', {k:round(data['Cache','Cache'][k],5) for k in 'ttft90 p99_ms bs slot_pct d_wait_share mean_wait d_wait99 d_hit kv_max kv_over'.split()})

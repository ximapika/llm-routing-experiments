from pathlib import Path
import json
P=('PD','Cache')
D=('Cache','Dynamic','Length','TPS','Sticky')
SEEDS=tuple(range(7,98,10))
SAMPLES=tuple(range(10))
RATES=(20,25,30,35,40,45,50,55,60,65,70,80,100)
def masks(rate):
    return SAMPLES if rate!=100 else (0,)
def tasks():
    jobs=[(pct,i,s,p,d,5,3) for s in SEEDS for pct in RATES for i in masks(pct) for p in P for d in D]
    assert len(jobs)==len(set(jobs))==12100
    return jobs
if __name__=='__main__':
    Path(__file__).with_name('full.json').write_text(json.dumps(tasks())+'\n')

"""Run all 64 pairs on the frozen 36% samples, including the ten previously measured pairs."""
from pathlib import Path
from itertools import product
import json

P=('Fixed','Dynamic','Length','Cache','Isolated','Sticky','Batch','PD')
D=('Fixed','Dynamic','Length','Cache','Isolated','Sticky','Batch','TPS')
SEEDS=tuple(range(7,98,10))
SAMPLES=tuple(range(10))
RATES=(36,)
def masks(pct):
    assert pct==36
    return SAMPLES
def tasks():
    jobs=[(36,i,s,p,d,5,3) for s,i,p,d in product(SEEDS,SAMPLES,P,D)]
    assert len(jobs)==len(set(jobs))==6400
    return jobs
if __name__=='__main__':
    Path(__file__).with_name('full.json').write_text(json.dumps(tasks())+'\n')

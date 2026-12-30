from itertools import product
from pathlib import Path
import json
P=('Fixed','Dynamic','Length','Cache','Isolated','Sticky','Batch','PD')
D=('Fixed','Dynamic','Length','Cache','Isolated','Sticky','Batch','TPS')
SEEDS=tuple(range(7,98,10))
SAMPLES=tuple(range(10))
SPLITS=((6,6),(7,5))
def tasks():
    ordering=('Cache','Dynamic','Length','Sticky','TPS','Fixed','Isolated','Batch')
    # Interleave both allocations, first completing a common set of reference runs.
    jobs=[(i,s,p,d,np,nd) for s,i,p,d,(np,nd) in product(SEEDS,SAMPLES,ordering[:1]+tuple(q for q in P if q!='Cache'),ordering,SPLITS)]
    assert len(jobs)==len(set(jobs))==12800
    return jobs
if __name__=='__main__':
    Path(__file__).with_name('full.json').write_text(json.dumps(tasks())+'\n')

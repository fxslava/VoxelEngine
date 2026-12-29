"""Separate full coverage, partial coverage and serviced demand in the cold stationary trace."""
from pathlib import Path
import csv
import gzip
from collections import defaultdict

HERE=Path(__file__).resolve().parent


def read():
    groups=defaultdict(list)
    with gzip.open(HERE/'pipeline.csv.gz','rt') as f:
        for r in csv.DictReader(f):
            if r['phase']=='fill':
                groups[r['scene'],r['id'],int(r['budget'])].append(r)
    for (scene,name,budget),rows in sorted(groups.items()):
        assert len(rows)==288
        def end(condition):
            return max((int(r['frame']) for r in rows if condition(r)),default=0)
        out=dict(scene=scene,id=name,budget=budget)
        for label,target in [('pct90',90),('pct99',99),('pct999',99.9),('exact',100)]:
            last=end(lambda r: not int(r['visible_pixels']) or 100*int(r['exact_pixels'])<target*int(r['visible_pixels']))
            out[label]=last+1 if last<len(rows) else None
            out[label+'_ms']=float(rows[last]['gpu_end_ms']) if last<len(rows) else None
        out.update(last_hole=end(lambda r:int(r['uncovered_pixels'])>0),
                   last_pending=end(lambda r:int(r['pending'])>0),
                   last_full_grant=end(lambda r:int(r['published'])==budget),
                   last_publication=end(lambda r:int(r['published'])>0),
                   exact_at_16=int(rows[15]['exact_pixels'])/int(rows[15]['visible_pixels']),
                   exact_at_64=int(rows[63]['exact_pixels'])/int(rows[63]['visible_pixels']),
                   publishes=sum(int(r['published']) for r in rows),
                   repeats=sum(int(r['repeated']) for r in rows),
                   latency_max=max(int(r['latency_max_frames']) for r in rows))
        yield out


if __name__=='__main__':
    rows=list(read())
    assert len(rows)==16
    with (HERE/'convergence.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

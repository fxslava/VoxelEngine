"""Early audit probes, excluded from the normal feedback report."""
import csv
from pathlib import Path
import sys
import statistics
from feedback_reduce import profile,tabular
from feedback_run import verify,SCENE,events
from validation import route

root=Path(sys.argv[1])
rows=[]
for directory,aggregate in [('auditGPU',1),('atomicGPU',0)]:
    for reduction in (1,8):
        f=root/directory/'timed'/f'P7a-gpu{reduction}'
        receipt=verify(f,False,'P7a','gpu',reduction)
        route.require_validated(root,SCENE,route.pose,*events(False),runtime=Path(receipt['command'][0]).parent)
        assert int(receipt['env']['ISOLITH_GEO_AGGREGATE'])==aggregate
        assert int(receipt['env']['ISOLITH_GEO_AUDIT'])==1
        with (f/'materials.csv').open() as source:
            data=sorted(csv.DictReader(source),key=lambda r:int(r['frame']))
        spans=profile(f,True,308)
        assert len(data)==313 and not any(int(r['feedback_overflow']) for r in data)
        for phase,lo,hi in [('still',1,224),('settled',193,224),('moving',225,308)]:
            window=data[lo-1:hi]
            row=dict(phase=phase,aggregate=aggregate,reduction=reduction,frames=len(window),
                     table_errors=0,keys_hash=route.sha(f/'materials.csv'),exe=receipt['exe'])
            for k in ('feedback_ms','compact_ms','plan_ms','publication_ms'):
                row[k]=statistics.mean(spans[i][k] for i in range(lo,hi+1))
            for k in ('request_keys','generated','evicted','capacity_deficit','exact_pixels','visible_pixels'):
                row[k]=statistics.mean(int(r[k]) for r in window)
            row['exact']=row['exact_pixels']/row['visible_pixels']
            rows.append(row)
tabular(Path(__file__).parent/'feedback/aggregation.csv',rows)

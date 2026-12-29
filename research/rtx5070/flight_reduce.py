"""Cross-check each real-time pose, retired GPU frame and material record before packaging."""
import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np
from flight import HERE, POLICIES, SCREEN, nodes, verify, route
from feedback import motion
from feedback_reduce import tabular, coverage

OUT=HERE/'flight'


def read(path):
    with path.open() as f:
        return {int(r['frame']):{k:float(v) for k,v in r.items()} for r in csv.DictReader(f)}


def validate_pose(camera):
    a=nodes().astype(float)
    d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(a,axis=0),axis=1))]
    v=d[-1]/13.5
    stamps=np.array([r['t'] for r in camera.values()])
    assert stamps[0]==0 and stamps[-1]>17.5 and np.all(np.diff(stamps)>0)
    tail=np.maximum(0,15-stamps)
    length=np.where(stamps<1.5,v*stamps**2/3,np.where(tail<1.5,d[-1]-v*tail**2/3,v*(stamps-.75)))
    expected=[np.interp(length,d,coord) for coord in a.T]
    expected+=[.85*np.sin(4*np.pi*length/d[-1]),v*np.minimum(1,np.minimum(stamps,tail)/1.5)]
    for k,data in zip(['x','y','z','yaw','speed'],expected):
        np.testing.assert_allclose([r[k] for r in camera.values()],data,rtol=0,atol=.00005)


def analyze(base,case):
    name,width,policy=case
    config=dict(id=name,width=width,policy=policy)
    folder,path,signature,receipt=verify(base,*case)
    position=Path(str(path)+'.csv')
    camera=read(position)
    assert list(camera)==list(range(101,101+len(camera)))
    validate_pose(camera)
    material=read(folder/'materials.csv')
    costs=read(folder/'materials.csv.policy.csv')
    bands=motion.check(folder)
    assert len(bands)==6*len(costs)==6*len(material) and len(material)==max(camera)+8
    rows=[]
    for i,stamp in camera.items():
        t=stamp['t']
        if t>=17.5:
            continue
        dt=1000*(camera[i+1]['t']-t)
        m,p=material[i],costs[i]
        assert p['policy']==POLICIES.index(policy) and p['budget_us']==600
        assert m['published']==m['generated']==p['pages']<=p['capacity']
        assert m['pool_slots']==419328 and stamp['gpu_ms']>0 and dt>0
        block=bands[6*(i-1):6*i]
        a=coverage(block)
        target=motion.aggregate(block)
        phase='accel' if t<1.5 else 'cruise' if t<13.5 else 'brake' if t<15 else 'stop'
        rows.append(dict(**config,**stamp,phase=phase,ms=dt,
            generation_us=p['bake_us']+p['detail_us'],bake_us=p['bake_us'],repair_us=p['detail_us'],
            pages=int(p['pages']),grant=int(p['capacity']),bias=p['bias'],flags=int(m['feedback_overflow']),
            evicted=int(m['evicted']),requests=int(m['request_keys']),uncovered_pixels=int(m['uncovered_pixels']),
            **a,**target))
    summary=summarize(rows)
    print(config,summary,flush=True)
    evidence=dict(**config,camera_sha256=signature,exe=receipt['exe'],env=receipt['env'],
                  shader=route.sha(Path(receipt['command'][0]).parent/'shaders/geoGenerator.hlsli'),
                  path_sha256=route.sha(path),trace_sha256=route.sha(position),
                  files={s:route.sha(folder/s) for s in ('materials.csv','materials.csv.policy.csv',
                    'materials.csv.bands.csv','materials.csv.motion.csv','run.json','engine.log')})
    return rows,config|summary,evidence


def summarize(rows):
    moving=[r for r in rows if r['phase']!='stop']
    stop=[r for r in rows if r['phase']=='stop']
    def col(k):
        return np.array([r[k] for r in moving],float)
    def weighted(k,valid=False):
        weight=col('visible')*col('ms')
        if valid:
            weight-=col('uncovered_pixels')*col('ms')
        return float(np.average(np.nan_to_num(col(k)),weights=weight))
    def recovery(pct):
        last_bad=max((i for i,r in enumerate(stop) if r['exact'] is None or r['exact']<pct),default=-1)
        return 1000*(stop[last_bad+1]['t']-15) if last_bad+1<len(stop) else None
    ms=col('ms')
    def low(frac):
        return 1000/np.sort(ms)[-math.ceil(len(ms)*frac):].mean()
    p50,p95,p99=np.percentile(ms,[50,95,99])
    return dict(fps=1000/ms.mean(),low1=low(.01),low01=low(.001),p50=p50,p95=p95,p99=p99,
        max_ms=ms.max(),over10=sum(ms>10),over16=sum(ms>16.67),over33=sum(ms>33.33),
        compliance=(col('generation_us')<=600).mean(),valid=1-weighted('uncovered'),
        exact=weighted('exact'),fallback=weighted('fallback'),deficit=weighted('deficit',True),
        recovery_ms=recovery(.95),frames=len(ms),recovery99_ms=recovery(.99),
        at_target=weighted('target_met'),generation_p95=np.percentile(col('generation_us'),95),
        generation_max=max(col('generation_us')),gpu_p95=np.percentile(col('gpu_ms'),95),
        pages_avg=col('pages').mean(),uncovered_peak=np.nanmax(col('uncovered')),
        flags=sum(r['flags']!=0 for r in rows),motion_end_s=sum(ms)/1000)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base',type=Path)
    parser.add_argument('--finalists',nargs='+',choices=POLICIES)
    args=parser.parse_args()
    cases=SCREEN+[(g,w,p) for g,w in [('P7a',1920),('P14b',2560),('P7a',2560)]
                  for p in (args.finalists or [])]
    OUT.mkdir(exist_ok=True)
    frames,summary,receipts=[],[],[]
    for case in cases:
        trace,row,evidence=analyze(args.base.resolve(),case)
        frames.extend(trace)
        summary.append(row)
        receipts.append(evidence)
    for k in ('exe','camera_sha256','path_sha256'):
        assert len({r[k] for r in receipts})==1
    tabular(OUT/'frames.csv.gz',frames)
    tabular(OUT/'summary.csv',summary)
    (OUT/'receipts.json').write_text(json.dumps(receipts,indent=2))

"""Matched production-cache timing. Use inside the serial workstation benchmark."""
import argparse
import csv
import json
import os
from pathlib import Path
import numpy as np
from w9_run import run
from w12_gallery import poses
from w12_residency import frame_ms

def replay(folder,fields):
    os.environ.update(ISOLITH_GEO_FIELDS=str(fields.resolve()),ISOLITH_MATERIALS='1',
        ISOLITH_GEO_ENABLE='1',ISOLITH_GEO_EVAL='1',ISOLITH_GEO_BATCH='768',
        ISOLITH_GRASS_MODE='0',ISOLITH_GRASS_PROFILE='1',ISOLITH_GEO_AO_QUALITY='0')
    actions=[]
    # Change only detail parameters. All page economics use the same height population.
    for i,quality in enumerate([1,2,0,2,1,0]*3):
        actions.append(dict(op='geology',quality=quality,atFrame=62+i*2))
    for i,enabled in enumerate([True,False,False,True,False,True,True,False]):
        actions.append(dict(op='geology',normals=enabled,atFrame=100+10*i))
    return run(Path('out/dev/src/editor').resolve(),folder,'assets/scenes/Mountain.scene',
               182,poses['Mountain'][0],script=actions,trace=True)

def stats(v):
    if not v: return None
    return dict(n=len(v),median=float(np.median(v)),p95=float(np.percentile(v,95)),p99=float(np.percentile(v,99)))

def read(path):
    with path.open() as f: return list(csv.DictReader(f))

def report(folder):
    trace=read(folder/'profile.csv.frames.csv')
    rows=sorted(read(folder/'materials.csv'),key=lambda r:int(r['frame']))
    frames=frame_ms(trace)
    out={}
    for title,lo,hi in [('cold',1,41),('warm',101,180)]:
        subset=[r for r in rows if lo<=int(r['frame'])<=hi]
        out[title]=dict(gpuMs=stats([ms for n,ms in frames.items() if lo<=n<=hi]),
            decodeMs=stats([float(r['gpu_us'])/1000 for r in subset if int(r['generated'])]),
            regenerated=sum(int(r['generated']) for r in subset),
            detailPages=sum(int(r['detail_pages']) for r in subset))
    events={}
    for r in trace:
        if r['lane'].startswith('GPU'):
            events.setdefault(r['scope'],{})[int(r['frame'])+1]=float(r['duration_ms'])
    repair=events['Geology gradients and AO']
    samples=[(f,x) for f,x in sorted(repair.items()) if 63<=f<=97 and f%2==1]
    out['rebuildFrames']=samples
    if len(samples)!=18: raise RuntimeError(f'Unexpected repair windows {samples}')
    q=[1,2,0,2,1,0]*3
    for level in range(3):
        out[f'quality{level}Ms']=stats([x for i,(f,x) in enumerate(samples) if q[i]==level])
    out['repairCount']=[r['detail_pages'] for r in rows if 63<=int(r['frame'])<=97 and int(r['frame'])%2==1]
    for name in ['Material index publication','Material decode','Material feedback','Geology gradients and AO']:
        out[name]=stats([v for f,v in events[name].items() if f<42])
    for enabled in (False,True):
        def warm(n):
            return 101<=n<181 and 2<=(n-101)%10<=8 and (int((n-101)//10) in (0,3,5,6))==enabled
        out[f'normals{enabled}Ms']=stats([v for f,v in events['Lighting_Pass'].items() if warm(f)])
    out['last']=rows[-1]
    (folder/'analysis.json').write_text(json.dumps(out,indent=2))
    print(json.dumps(out))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('--fields',type=Path)
    a=parser.parse_args()
    if a.fields and not replay(a.out.resolve(),a.fields): raise SystemExit(1)
    report(a.out.resolve())

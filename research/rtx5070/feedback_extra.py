"""Separate full temporal cycles and no-diagnostic production-cost checks."""
import csv
import json
import os
from pathlib import Path
import sys
import numpy as np
from feedback_run import verify, events, GEN, route, deploy, run, configure, HERE, SCENE
from feedback_reduce import tabular, OUT
from w121_metrics import times


def trial(base,mode,side,name,stationary):
    label=('hold' if stationary else 'clean')+f'-{name}-{mode}{side}'
    folder=base/'supplement'/label
    runtime=folder.parent/(label+'-runtime')
    exe=Path('out/dev/src/editor/EditorDx12.exe').resolve()
    if not runtime.exists():
        deploy(runtime,base,name,exe)
    if route.sha(runtime/'EditorDx12.exe')!=route.sha(exe):
        raise ValueError('Stale runtime')
    script,n=([],4352 if side==8 else 1024) if stationary else events(False)
    signature=route.require_validated(base,SCENE,route.pose,script,n,runtime=runtime)
    for k in list(os.environ):
        if k.startswith(('ISOLITH_GEO_','ISOLITH_MATERIAL_','ISOLITH_TURN_')):
            os.environ.pop(k)
    configure(HERE.parent/'uhd630',512,1,4096)
    os.environ.update(ISOLITH_GEO_GPU=str(int(mode=='gpu')),ISOLITH_GEO_STRATEGY='Legacy',ISOLITH_GEO_BUDGET_US='0',ISOLITH_GEO_REDUCTION=str(side),
                      ISOLITH_GEO_DISTANCE=str(int(stationary)),ISOLITH_MATERIAL_COVERAGE=str(int(stationary)),
                      ISOLITH_VSYNC='0')
    if not (folder/'run.json').exists():
        if not run(runtime,folder,'assets/scenes/Mountain.scene',n,route.pose,script=script,trace=stationary):
            raise RuntimeError(folder)
    route.verify_replay(folder,route.pose,script)
    log=(folder/'engine.log').read_text(encoding='utf-8-sig',errors='replace')
    assert all(s in log for s in ('syncInterval=0 presentFlags=0x200','frameLimiter=none','RTX 5070'))
    assert ('[MaterialGPU]' in log)==(mode=='gpu')
    assert (folder/'materials.csv').exists()==stationary
    cfg=dict(id=name,path=mode,reduction=side,camera_sha256=signature,exe=route.sha(exe),
             run_sha256=route.sha(folder/'run.json'),profile_sha256=route.sha(folder/'profile.csv.frames.csv'))
    return folder,cfg


def hold(base):
    from hierarchy import heatmap
    summaries,raw=[],[]
    for side in [8,4]:
        for name in GEN:
            folder,cfg=trial(base,'gpu',side,name,True)
            bands=heatmap.check(folder)
            with (folder/'materials.csv').open() as f:
                data=sorted(csv.DictReader(f),key=lambda r:int(r['frame']))
            assert all(int(r['feedback_overflow'])==0 and int(r['published'])<=4096 for r in data)
            row=dict(**cfg,frames=len(data),sha256=route.sha(folder/'materials.csv'))
            for i,r in enumerate(data):
                group=bands[6*i:6*i+2]
                r['near_visible']=sum(b['visible'] for b in group)
                r['near_exact']=sum(b['exact'] for b in group)
                raw.append(dict(id=name,reduction=side,**r))
            for prefix,x,y in [('near','near_visible','near_exact'),('global','visible_pixels','exact_pixels')]:
                bad=max((i for i,r in enumerate(data,1) if int(r[x])!=int(r[y])),default=0)
                hit=next((i for i,r in enumerate(data,1) if i>bad and int(r[x])),None)
                row[prefix+'_frame']=hit
                row[prefix+'_retirement_ms']=float(data[hit-1]['elapsed_us'])/1000 if hit else None
            row['last_publication']=max(int(r['frame']) for r in data if int(r['published']))
            for i in [224,512,1024,2048,4096]:
                row['exact_'+str(i)]=sum(int(r['exact_pixels']) for r in data[i-64:i])/sum(int(r['visible_pixels']) for r in data[i-64:i]) if len(data)>=i else None
            row['final_evictions']=sum(int(r['evicted']) for r in data[-64:])
            summaries.append(row)
            tabular(OUT/'long.csv',summaries)
            print(row,flush=True)
    tabular(OUT/'long-frames.csv.gz',raw)


def clean(base):
    result=[]
    for mode,side in [('gpu',8),('original',1),('gpu',1)]:
        for name in GEN:
            folder,cfg=trial(base,mode,side,name,False)
            gpu,elapsed,scopes=times(folder)
            with (folder/'profile.csv.frames.csv').open() as f:
                cpu={int(e['frame'])+1:float(e['duration_ms']) for e in csv.DictReader(f)
                     if e['lane']=='CPU' and e['scope']=='Frame'}
            for phase,a,z in [('cold',1,224),('settled',193,224),('rapid',249,308)]:
                window=range(a,z+1)
                row=dict(**cfg,phase=phase,frames=len(window))
                assert not any('Material pixel coverage' in scopes[i] for i in window)
                for lane,values in [('gpu',gpu),('cpu',cpu)]:
                    for q in (50,95,99):
                        row[lane+'_p'+str(q)]=np.percentile([values[i] for i in window],q)
                result.append(row)
            tabular(OUT/'clean.csv',result)


if __name__=='__main__':
    base=Path(sys.argv[1])
    hold(base)
    if '--clean' in sys.argv:
        clean(base)

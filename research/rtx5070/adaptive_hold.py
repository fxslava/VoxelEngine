"""Long motion-adaptive rest plus paired no-coverage cost checks."""
from pathlib import Path
import csv
import json
import os
import sys
import numpy as np
from adaptive_run import events, GEN, route, deploy, run, configure, HERE, SCENE
from feedback.motion import check
from feedback_reduce import tabular
from w121_metrics import times

OUT=HERE/'adaptive'


def launch(base,name,hold,budget=600):
    label=('rest' if hold else 'clean')+f'-{name}-{budget}'
    folder=base/'adaptive-extra'/label
    runtime=folder.parent/(label+'-runtime')
    exe=Path('out/dev/src/editor/EditorDx12.exe').resolve()
    if not runtime.exists():
        deploy(runtime,base,name,exe)
    if route.sha(runtime/'EditorDx12.exe')!=route.sha(exe):
        raise ValueError('Stale runtime')
    script,n=([],4352) if hold else events(False)
    signature=route.require_validated(base,SCENE,route.pose,script,n,runtime=runtime)
    for k in list(os.environ):
        if k.startswith(('ISOLITH_GEO_','ISOLITH_MATERIAL_','ISOLITH_TURN_')):
            os.environ.pop(k)
    configure(HERE.parent/'uhd630',512,1,4096)
    os.environ.update(ISOLITH_GEO_GPU='1',ISOLITH_GEO_REDUCTION='8',ISOLITH_GEO_STRATEGY='MotionAdaptive',
                      ISOLITH_GEO_BUDGET_US=str(budget),ISOLITH_GEO_TICK_US='16667',ISOLITH_GEO_DISTANCE=str(int(hold)),
                      ISOLITH_MATERIAL_COVERAGE=str(int(hold)),ISOLITH_VSYNC='0')
    if not (folder/'run.json').exists():
        if not run(runtime,folder,'assets/scenes/Mountain.scene',n,route.pose,script=script,trace=hold):
            raise RuntimeError(folder)
    route.verify_replay(folder,route.pose,script)
    log=(folder/'engine.log').read_text(encoding='utf-8-sig',errors='replace')
    assert all(s in log for s in ('syncInterval=0 presentFlags=0x200','frameLimiter=none','RTX 5070','[MaterialGPU] reduction=8'))
    assert (folder/'materials.csv').exists()==hold
    cfg=dict(id=name,budget=budget,camera_sha256=signature,exe=route.sha(exe),
             run_sha256=route.sha(folder/'run.json'),profile_sha256=route.sha(folder/'profile.csv.frames.csv'))
    return folder,cfg


def main(base):
    summary,raw,clean=[],[],[]
    for name in GEN:
        f,cfg=launch(base,name,True)
        bands=check(f)
        def load(file):
            with (f/file).open() as stream:
                return sorted(csv.DictReader(stream),key=lambda r:int(r['frame']))
        data=load('materials.csv')
        policy=load('materials.csv.policy.csv')
        assert len(data)==len(policy)==4352
        for i,(r,p) in enumerate(zip(data,policy)):
            assert int(r['feedback_overflow'])==0 and int(r['published'])==int(p['pages'])<=int(p['capacity'])
            assert float(p['bias'])==0
            area=bands[6*i:6*i+2]
            r.update(near_visible=sum(b['visible'] for b in area),near_exact=sum(b['exact'] for b in area))
            raw.append(dict(id=name,**r)|p)
        row=dict(**cfg,frames=len(data),sha256=route.sha(f/'materials.csv'))
        for region,x,y in [('near','near_visible','near_exact'),('global','visible_pixels','exact_pixels')]:
            for pct in [95,99,100]:
                bad=max((i for i,r in enumerate(data,1) if int(r[x])*pct>100*int(r[y])),default=0)
                hit=next((i for i,r in enumerate(data,1) if i>bad and int(r[x])),None)
                key=region+str(pct)
                row[key+'_frame']=hit
                row[key+'_retirement_ms']=float(data[hit-1]['elapsed_us'])/1000 if hit else None
        row.update(last_publication=max(int(r['frame']) for r in data if int(r['published'])),
                   final_evictions=sum(int(r['evicted']) for r in data[-64:]),
                   exact_last64=sum(int(r['exact_pixels']) for r in data[-64:])/sum(int(r['visible_pixels']) for r in data[-64:]))
        summary.append(row)
        tabular(OUT/'long.csv',summary)
        print(row,flush=True)
    tabular(OUT/'long-frames.csv.gz',raw)
    for name in GEN:
        for budget in (600,2000):
            f,cfg=launch(base,name,False,budget)
            gpu,elapsed,scopes=times(f)
            with (f/'profile.csv.frames.csv').open() as stream:
                cpu={int(e['frame'])+1:float(e['duration_ms']) for e in csv.DictReader(stream)
                     if e['lane']=='CPU' and e['scope']=='Frame'}
            for phase,a,z in [('cold',1,160),('travel',161,232),('stop',233,372)]:
                window=range(a,z+1)
                row=dict(**cfg,phase=phase,frames=len(window))
                assert not any('Material pixel coverage' in scopes[i] for i in window)
                for lane,values in [('gpu',gpu),('cpu',cpu)]:
                    for q in (50,95,99):
                        row[lane+'_p'+str(q)]=np.percentile([values[i] for i in window],q)
                clean.append(row)
            tabular(OUT/'clean.csv',clean)


if __name__=='__main__':
    main(Path(sys.argv[1]))

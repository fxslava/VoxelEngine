"""Run matched Release routes using the prior verified executable in a private runtime."""
import re,sys,shutil,json,csv
from pathlib import Path
from w9_run import run
from w121_replay import configure
from w121_metrics import times,distribution
from w12_tiling import POSES

root=Path(sys.argv[1])
runtime=root/'editor'
variants=['Ref',*sys.argv[2:]]
# The capture build and the timing build share assets and DLLs.
if not (root/'CaptureDx12.exe').exists():
    shutil.copyfile(runtime/'EditorDx12.exe',root/'CaptureDx12.exe')
shutil.copyfile('out/dev/src/editor/EditorDx12.exe',runtime/'EditorDx12.exe')

def route(scene,pool,trial,name):
    target,budget,dwell=(.5,2048,102) if pool==256 else (1,4096,126)
    configure(root.parent,pool,target,budget)
    folder=root/'paired'/f'{scene}-{pool}-{trial}-{name}'
    if (folder/'summary.json').exists():
        return
    for src in (root/name).glob('geo*.hlsl*'):
        shutil.copyfile(src,runtime/'shaders'/src.name)
    pose=POSES['Close']
    x,y,z=pose[:3]
    actions=[dict(op='teleport',atFrame=dwell+i,eye=[x+.14*(i+1),y,z+.045*i]) for i in range(24)]
    for i in range(12):
        actions.append(dict(op='teleport',atFrame=dwell+24+i,eye=[-250+i*17,215,-290+i*11]))
    actions.append(dict(op='teleport',atFrame=dwell+36,eye=[-105.47,34,8]))
    centre=[-105.47,30.3,17.1]
    actions.extend([dict(op='voxel',atFrame=dwell+58,dabs=[dict(tool='subtract',center=centre,radius=5.5,strength=1)]),
                    dict(op='fieldDab',atFrame=dwell+68,field='Reddish Granite / ridge',center=centre,radius=9,value=[1,0,0,0])])
    end=dwell+126
    actions.sort(key=lambda action:action['atFrame'])
    if not (folder/'run.json').is_file() and not run(runtime,folder,'assets/scenes/'+scene+'.scene',end,pose,script=actions,trace=True,shots=False):
        raise RuntimeError(folder)
    assert json.loads((folder/'run.json').read_text())['ok']
    log=(folder/'engine.log').read_text(encoding='utf-8-sig',errors='replace')
    assert 'Intel(R) UHD Graphics 630' in log and 'Loaded four editable' in log and 'voxel ok=true' in log
    rows=sorted([{k:float(v) for k,v in row.items()} for row in csv.DictReader((folder/'materials.csv').open())],key=lambda r:r['frame'])
    assert len(rows)==end and all(r['published']==r['generated']<=budget for r in rows)
    spans,ms,gpu=times(folder)
    paint=int(re.search(r'fieldDab frame (\d+)',log)[1])
    fixed=rows[:dwell]
    last_bad=max((i+1 for i,r in enumerate(fixed) if not r['visible_pixels'] or r['exact_pixels']!=r['visible_pixels']),default=0)
    full=last_bad+1 if last_bad<dwell else None
    data=dict(id=name,trial=trial,scene=scene,pool=pool,target=target,budget=budget,stationary_frames=dwell,
              resident=full,resident_ms=ms.get(full),paint_frame=paint)
    for phase,first,last in [('cold',1,12),('stationary',1,dwell),('flight',dwell+1,dwell+24),
                             ('rapid',dwell+25,dwell+36),('sculpt',dwell+59,paint),('repaint',paint+1,end)]:
        # The last in-flight profiler frames may lack a retired timestamp.
        last=min(last,max(ms))
        batch=rows[first-1:last]
        def total(k):return sum(r[k] for r in batch)
        wall=ms[last]-ms.get(first-1,0)
        data[phase]=dict(first=first,last=last,gpu=distribution([spans[i] for i in range(first,last+1)]),
            pages=total('published'),per_frame=total('published')/len(batch),
            useful=total('useful_published'),useful_per_frame=total('useful_published')/len(batch),
            useful_per_s=total('useful_published')*1000/wall,bake_ms=total('gpu_us')/1000,
            detail_ms=sum(gpu[i].get('Geology gradients and AO',0) for i in range(first,last+1)),
            exact=total('exact_pixels')/max(1,total('visible_pixels')),holes=total('uncovered_pixels'),
            invalidations=total('invalidated'),refreshed=total('refreshed'),elapsed_ms=wall)
    (folder/'summary.json').write_text(json.dumps(data,indent=2))
    print(folder.name,full,data['resident_ms'],data['repaint']['invalidations'],flush=True)
for scene in ['Mountain','MountainCaves']:
    for pool in [256,512]:
        for trial in range(2):
            for name in (variants if not trial else variants[::-1]):
                route(scene,pool,trial,name)

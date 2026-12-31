"""Focused matched ground-detail probes. Run under the slot benchmark lock."""
import csv
import hashlib
import os
import re
import subprocess
import sys
import time
import numpy as np
from PIL import Image
from w17_vegetation import HOME,SLOT,read,write,prepare,sky


def capture(case,report):
    out=report/case
    scene,table,tile=prepare('FullMountain',out)
    doc=read(scene)
    vista=case in ('vista','relaxed','finished')
    doc['virtualMaterial'].update(vegetation=vista,geologySuppression=0. if case=='relaxed' else 1.)
    write(scene,doc)
    graph=HOME/'assets/materials'/('MountainLOD.isograph' if case in ('tuned','finished') else 'FullMountain.isograph')
    model=read(graph)
    if case in ('micro','meso','macro','mip'):
        model['id']='probe-'+case
        if case=='mip':
            model['nodes'].append(dict(id='bias',type='LOD.MipFootprint',x=0,y=0,values={'bias':-0.65}))
            for node in model['nodes']:
                if node['type']=='Material.Triplanar':
                    model['edges'].append(dict(to=node['id'],input='footprint',output='result',**{'from':'bias'}))
        else:
            for node in model['nodes']:
                if node['type']=='Material.Scales':
                    node['values']['influence']=[int(name==case) for name in ('micro','meso','macro')]
        graph=HOME/'assets/materials'/f'{report.name}-{case}.isograph'
        assert not graph.exists()
        write(out/'probe.isograph',model)
        write(graph,model)
    cfg=dict(PROFILE='integrated',PRESET=9,QUALITY=2,EV=0,VSYNC=0,CAMERA_LIGHT=0,ASSET_MAP=table,
             GEO_DIRECT=1,GEO_EVAL=0,VG_ALLOCATOR=2,MESH_MIB=512,FIXED_REPLAY=1,REVIEW_FOV=60,
             GRASS_MODE=0,GRASS_VOXEL=1,GRASS_REAL=1,GRASS_REFINEMENT=1,BAKE_AUDIT=1,
             DISTRIBUTIONS=HOME/'assets/distributions',VEGETATION_TILE=tile,MATERIAL_TRACE=out/'materials.csv',
             COATING=1,SPATIAL_PAIRS=1,COATING_GRAPH=graph.relative_to(HOME).as_posix(),FIELD_CASE='D',
             FULL_MOUNTAIN=HOME/'assets/materials/FullMountain.bin',SURFACE_EXECUTION=1,
             REVIEW_EXPORT=1,SCRIPT_CAPTURE_ONLY=1)
    env={k:v for k,v in os.environ.items() if not k.startswith('ISOLITH_')}
    env.update(APPDATA=str(out),LOCALAPPDATA=str(out),TMP=str(out),TEMP=str(out))
    env.update({'ISOLITH_'+k:str(v) for k,v in cfg.items()})
    tick=7800 if case in ('mip','tuned') else 3500
    actions=[sky(1,14),dict(op='capture',label='ground',atFrame=tick)]
    if case=='base':
        actions+=[dict(op='geology',view=25,atFrame=tick+5),dict(op='capture',label='levels',atFrame=tick+15)]
    write(out/'actions.json',actions)
    cmd=[HOME/'EditorDx12.exe','--no-splash','--scene',scene,'--headless-size',960,540,
        '--headless-camera',-99.4,35.9,14,'--headless-pitch',.95,'--headless-pivot',6,
        '--exit-after-frame',tick+30,'--terrain-script',out/'actions.json','--capture-dir',out]
    print(out,flush=True)
    try:
        with (out/'console.log').open('wb') as f:
            subprocess.run(list(map(str,cmd)),cwd=HOME,env=env,stdout=f,stderr=f,timeout=300,check=True)
    finally:
        if (out/'probe.isograph').exists() and graph.read_bytes()==(out/'probe.isograph').read_bytes():
            graph.unlink()
    log=(out/'console.log').read_text(errors='replace')
    assert '[Graph] ready' in log and 'Frame limit reached' in log and 'ok=false' not in log
    with (out/'materials.csv').open() as f:
        rows=[r for r in csv.DictReader(f) if int(r['frame'])<=tick+2]
    assert int(rows[-1]['graph_active']) and any(int(r['vista_pages']) for r in rows)==vista
    frames=dict(re.findall(r'\[ModelCapture\] (\S+) frame (\d+)',log))
    def region(label):
        with Image.open(out/f'frame-{frames[label]}.png') as pic:
            return np.asarray(pic,dtype=float)[240:510,120:840,:3]/255.
    y=region('ground')@np.array([.2126,.7152,.0722])
    def contrast(d):
        return float(np.sqrt(.5*(np.mean((y[d:,:]-y[:-d,:])**2)+np.mean((y[:,d:]-y[:,:-d])**2))))
    data=dict(mean=y.mean(),std=y.std(),rms={str(i):contrast(i) for i in (1,4,12)},frames=frames,
              graph=model['id'],vista=vista,exact=int(rows[-1]['exact_hits'])/max(1,int(rows[-1]['exact_requests'])))
    if case=='base':
        data['displayLodQuantiles']=np.percentile(region('levels')[:,:,0]*12-5,[5,50,95]).tolist()
    write(out/'result.json',data)
    print(data,flush=True)
    return data


if __name__=='__main__':
    assert read(SLOT.with_suffix('.lease.json'))['state'].lower()=='benchmarking'
    report=SLOT/'reports'/f'detail-{time.time_ns()}'
    report.mkdir()
    def digest():
        return hashlib.sha256((HOME/'EditorDx12.exe').read_bytes()).hexdigest()
    index={'exe':digest()}
    for case in sys.argv[1:] or ['base','vista','relaxed','micro','meso','macro','mip','tuned','finished']:
        index[case]=capture(case,report)
        assert digest()==index['exe']
        write(report/'results.json',index)

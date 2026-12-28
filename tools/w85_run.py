"""Run from the sparse checkout under isolith_slot.ps1 benchmark."""
import argparse, hashlib, json, os, subprocess, time
from pathlib import Path
from w85 import binary, initial, prepare, resolve, scene, settings, slot

def route(name):
    script=[]
    def move(f,eye): script.append(dict(op='teleport',atFrame=f,eye=eye))
    def line(f,n,a,b):
        for i in range(1,n+1): move(f+i-1,[x+(y-x)*i/n for x,y in zip(a,b)])
    if name=='Recovery':
        # The short CUDA flight can depart before any L0 reaches the screen.
        a=[486,24,-348]
        line(200,50,a,[-625,260,650])
        line(320,50,[-625,260,650],a)
        return a+[1.05,24],560,script,[]
    if name=='Flight':
        a=initial[:3]
        b=[-625,260,650]
        line(100,50,a,b)
        line(220,50,b,a)
        return initial,390,script,[]
    if name=='Cave':
        line(44,20,[465,4,-350],[465,0,-340])
        move(102,[-304.6875,-42.1875,-171.875])
        line(148,35,[-304.6875,-42.1875,-171.875],[-296,-41,-162])
        return [465,4,-350,-.22,12],240,script,[]
    if name=='EditControl':
        return [486,24,-348,1.05,24],130,[],['--exercise-clay',0,6,'--exercise-stroke','idle','--sculpt-start',75]
    if name=='Edit':
        return [486,24,-348,1.05,24],320,[],['--exercise-clay',0,6,'--exercise-stroke','continuous','--sculpt-start',75]
    if name=='Vista':
        return [92,260,-530,.29,40],124,[],[]
    raise ValueError(name)

def run(k,name,mode,out,inputs):
    pose,n,script,flags=route(name)
    folder=out/k/name
    folder.mkdir(parents=True)
    prepare(folder,inputs)
    env={a:v for a,v in os.environ.items() if not a.startswith('ISOLITH_')}
    env.update(settings(k))
    env.update(ISOLITH_ASSET_MAP=str(folder/'assets.tsv'),ISOLITH_LONG_PROFILE='1',
               ISOLITH_FIXED_REPLAY='1')
    if name in ('Flight','Cave','Recovery'): env['ISOLITH_CONTACT_SHOTS']='1'
    if name=='Cave': env['ISOLITH_TURN_TEST']='1'
    for var in ['APPDATA','LOCALAPPDATA','TEMP','TMP']: env[var]=str(folder/'private')
    if mode=='trace':
        for var,path in dict(VG_TRACE='compute.csv',VG_TIMELINE='timeline.csv',PAGE_TRACE='events.csv',
                             RASTER_TRACE='lod.csv',MATERIAL_TRACE='materials.csv').items():
            env['ISOLITH_'+var]=str(folder/path)
        env.update(ISOLITH_TRACE_INPUT='1',ISOLITH_DECISIONS='1')
    if mode=='recovery':
        env['ISOLITH_RASTER_TRACE']=str(folder/'lod.csv')
    if mode=='pace': env['ISOLITH_TEARING']='1'
    if mode=='debug':
        flags+=['--debug-layer']
        if k in 'AB': flags+=['--dred']
    if mode=='coverage':
        assert name=='Cave'
        env.update(ISOLITH_DEPTH_CAPTURE='1',ISOLITH_RASTER_TRACE=str(folder/'lod.csv'))
        flags+=['--capture-dir',folder]
        for f in (65,100,141,145,146,147,148,238,239):
            script.append(dict(op='capture',atFrame=f-1,label=str(f)))
        script.sort(key=lambda i:i['atFrame'])
    if mode=='image':
        flags+=['--capture-dir',folder]
        if name=='Cave':
            for f in (65,100,146,238,239): script.append(dict(op='capture',atFrame=f-1,label=str(f)))
            script.sort(key=lambda i:i['atFrame'])
    if script:
        (folder/'script.json').write_text(json.dumps(script))
        flags+=['--terrain-script',folder/'script.json']
    cmd=list(map(str,[binary(k),'--no-splash','--scene',scene,'--headless-size',1920,1080,
                      '--initial-camera',*pose,'--exit-after-frame',n,'--profile-dump',folder/'profile.csv',*flags]))
    if mode=='nsys':
        exe=next(Path('C:/Program Files/NVIDIA Corporation').glob('Nsight Systems */target-windows-x64/nsys.exe'))
        env.update(ISOLITH_PAGE_TRACE=str(folder/'events.csv'))
        cmd=[str(exe),'profile','--trace=dx12,cuda','--sample=none','--dx12-wait-calls=true','--export=sqlite','-o',str(folder/'cap'),*cmd]
    record=dict(scene="MountainCaves",terrainRevision=288,arm=k,mode=mode,command=cmd,env={a:v for a,v in env.items() if a.startswith('ISOLITH_')},
                head=subprocess.check_output(['git','rev-parse','HEAD']).decode().strip(),
                sha256=hashlib.sha256(binary(k).read_bytes()).hexdigest())
    print(folder,flush=True)
    before=time.monotonic()
    with (folder/'console.log').open('wb') as log:
        rc=subprocess.run(cmd,cwd=folder,env=env,stdout=log,stderr=log,timeout=160).returncode
    record.update(returncode=rc,elapsed=time.monotonic()-before)
    (folder/'run.json').write_text(json.dumps(record,indent=2))
    t=(folder/'logs/engine.log' if mode=='nsys' else folder/'console.log').read_text(errors='replace')
    if rc or 'Frame limit reached' not in t or 'RTX 5070' not in t or 'seed 7349 L5 features 32' not in t:
        raise RuntimeError(f'{folder} failed {rc}')
    print(f'{record["elapsed"]:.2f} s',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['perf','trace','image','debug','nsys','pace','recovery','coverage'])
    ap.add_argument('arms')
    ap.add_argument('cases',nargs='+')
    ap.add_argument('--output')
    args=ap.parse_args()
    assets=json.loads((slot/'reports/inputs.json').read_text())['assets']
    if assets!=resolve():
        raise ValueError('Asset map does not match the current checkout')
    if args.output and (Path(args.output).name!=args.output or args.output in ('.','..')):
        ap.error('Use a single new evidence directory name')
    if not set(args.arms)<=set('ABCD'):
        ap.error('Expected arms from ABCD')
    assert json.loads(Path(assets[scene]['source']).read_text())['voxelSnapshot']['terrainRevision']==288
    for case in args.cases:
        for k in args.arms:
            run(k,case,args.mode,slot/'reports'/(args.output or args.mode),assets)

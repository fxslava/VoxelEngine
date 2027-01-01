"""Run from a leased integration checkout inside isolith_slot benchmark."""
from pathlib import Path
import argparse, csv, json, os, shutil, subprocess, time, hashlib

def run(root, runtime, name, scene, mode, route, frames, capture=False, debug=False, spawn=None, script=None, size=(960,540)):
    out=root/name
    out.mkdir(parents=True)
    env={k:v for k,v in os.environ.items() if not k.startswith('ISOLITH_')}
    prefs=out/'prefs'
    prefs.mkdir()
    env.update(APPDATA=str(prefs),LOCALAPPDATA=str(prefs),ISOLITH_VSYNC='0',ISOLITH_DRED='1',
        ISOLITH_VEHICLE=mode,ISOLITH_DRIVE_ROUTE=route,ISOLITH_DRIVE_TRACE=str(out/'frames.csv'),
        ISOLITH_PROFILE='integrated',ISOLITH_QUALITY='2',ISOLITH_VG_ALLOCATOR='2',ISOLITH_GEO_DIRECT='1',
        ISOLITH_CAMERA_LIGHT='1' if scene=='MountainCaves' else '0')
    env['ISOLITH_PRESENT_TRACE']=str(out/'present.csv')
    if (runtime/'assets.tsv').exists():
        env['ISOLITH_ASSET_MAP']=str(runtime/'assets.tsv')
    if spawn: env['ISOLITH_DRIVE_SPAWN']=spawn
    cmd=[runtime/'EditorApp.exe','--backend','dx12','--scene','assets/scenes/'+scene+'.scene','--no-splash',
        '--headless-size',*size,'--exit-after-frame',frames,'--profile-dump',out/'profile.json']
    if scene=='Mountain': cmd+=['--headless-camera',-175,18,-64,'--headless-pitch',.28,'--headless-pivot',7]
    if route=='reload': cmd+=['--switch-scene','assets/scenes/Untitled.scene']
    if capture: cmd+=['--capture-dir',out]
    if debug: cmd+=['--debug-layer']
    if route=='edit':
        def brush(frame,tool,position,radius):
            return dict(op='voxel',atFrame=frame,layer=1901,order=100,dabs=[
                dict(tool=tool,center=position,radius=radius,strength=1,hardness=1)])
        script=[brush(80,'subtract',[-175,14,-56.64],3.1),
                dict(op='undo',atFrame=110),dict(op='redo',atFrame=131),
                dict(op='undo',atFrame=192),
                brush(226,'add',[-181,12,-54.4],1.4),
                brush(266,'subtract',[-187.5,11.65,-57.0],1.0)]
    if script:
        (out/'edit.json').write_text(json.dumps(script))
        cmd+=['--terrain-script',out/'edit.json']
    cmd=list(map(str,cmd))
    print(name,scene,mode,route,frames,flush=True)
    start=time.monotonic()
    with (out/'stdout.log').open('wb') as stream:
        r=subprocess.run(cmd,cwd=runtime,env=env,stdout=stream,stderr=stream)
    duration=time.monotonic()-start
    shutil.copyfile(runtime/'logs/engine.log',out/'engine.log')
    with (runtime/'EditorDx12.exe').open('rb') as binary:
        digest=hashlib.file_digest(binary,'sha256').hexdigest()
    (out/'run.json').write_text(json.dumps(dict(command=cmd,env={k:v for k,v in env.items() if k.startswith('ISOLITH_')},
        elapsed=duration,returncode=r.returncode,sha256=digest),indent=2))
    if mode=='record' and (runtime/'vehicle-replay.jsonl').exists():
        shutil.copyfile(runtime/'vehicle-replay.jsonl',out/'vehicle-replay.jsonl')
    if r.returncode: raise RuntimeError(f'{name} failed {r.returncode}')
    data=list(csv.DictReader((out/'frames.csv').open()))
    if len(data)!=frames: raise RuntimeError(f'{name} frame count {len(data)}')
    print(name,round(duration,1),data[-1],flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('folder',type=Path)
    a.add_argument('--runtime',type=Path,default=Path('out/dev/src/editor'))
    a.add_argument('--case',action='append',required=True,help='name,scene,mode,route,frames')
    a.add_argument('--shots',action='store_true')
    a.add_argument('--debug',action='store_true')
    a.add_argument('--spawn')
    args=a.parse_args()
    for spec in args.case:
        name,scene,mode,route,frames=spec.split(',')
        run(args.folder.resolve(),args.runtime.resolve(),name,scene,mode,route,int(frames),args.shots,args.debug,args.spawn)


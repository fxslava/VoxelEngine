"""Replay a native editor in a disposable package under the ISOLITH adapter lock."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from cine_perf import parse_events

cases = ['Cave', 'Flight', 'Height', 'Clay', 'Smooth', 'Boundary', 'Empty', 'Clay256', 'Flight128', 'Flight256']
poses = dict(Cave=[-304.6875, -42.1875, -171.875, 0, 8], Height=[0,544,-28,.55,30],
             Clay=[-166.0156,517,-1.5,1.45,30], Flight=[0,640,-28,.95,30])


def scenario(key):
    route = key.rstrip('0123456789')
    mountain = route.startswith('Cave')
    terrain = 'MountainCaves' if mountain else 'Canyon'
    if mountain and route != 'Cave':
        route=route[4:]
    pose = poses.get(route, poses['Height' if route in ('Empty','Boundary') else 'Clay'])
    n, flags, script = 160, [], []
    if mountain:
        pose=poses['Cave']
    if route in ('Flight','Transit'):
        n = 254
        for start, direction in [(76,range(41)),(145,range(40,-1,-1))]:
            for i, t in enumerate(direction):
                if route=='Transit':
                    t*=.5
                eye=[pose[0]+t*.35,pose[1],pose[2]+t*.48] if mountain else [t*12,640,-28+t*6]
                script.append(dict(op='teleport',atFrame=start+i,eye=eye))
    if route in ('Height','Boundary'):
        n = 210
        flags = ['--show-sculpt','--exercise-sculpt-live','height','--sculpt-start','55']
        if route == 'Height':
            flags.append('--stationary-sculpt')
    if route in ('Clay','Smooth'):
        n = 315
        flags = ['--exercise-clay','0','10','--exercise-stroke','cut' if route=='Clay' else 'shift','--sculpt-start','55']
    if route == 'Empty':
        script = [dict(op='primitive',shape='Sphere',name='Test',center=[0,548,4],radius=10,blend=0,atFrame=62),
                  dict(op='voxel',dabs=[dict(tool='add',center=[0,540,-4],radius=9,strength=1)],atFrame=99),
                  dict(op='voxel',dabs=[dict(tool='subtract',center=[0,540,-4],radius=10,strength=1)],atFrame=127)]
        n=200
    return terrain, pose, n, flags, script


def run(package, folder, key, trace, shots=False, overrides=None, diagnostics=False):
    terrain, pose, n, flags, script = scenario(key)
    control = key.endswith('Control')
    if control:
        terrain,pose,_,_,_=scenario(key[:-7])
        n,flags,script=190,[],[]
    folder.mkdir(parents=True)
    env = {k:v for k,v in os.environ.items() if not k.startswith('ISOLITH_')}
    env.update(APPDATA=str(folder/'prefs'),LOCALAPPDATA=str(folder/'prefs'),
               # Keep the historical control explicit across profile-default changes.
               ISOLITH_PROFILE='integrated', ISOLITH_VERTEX_BYTES='60', ISOLITH_VG_ALLOCATOR='0',
               ISOLITH_MESH_MIB=key[-3:] if key[-1].isdigit() else '512')
    if terrain=='MountainCaves':
        env['ISOLITH_CAMERA_LIGHT']='1'
    if overrides:
        env.update(overrides)
    if trace in ('time','full'):
        env.update(ISOLITH_VG_TRACE=str(folder/'compute.csv'),ISOLITH_VG_TIMELINE=str(folder/'timeline.csv'))
    if trace in ('full','legacy'):
        env.update(ISOLITH_PAGE_TRACE=str(folder/'events.csv'),ISOLITH_DECISIONS='1',
                   ISOLITH_TRACE_INPUT='1',ISOLITH_RASTER_TRACE=str(folder/'lod.csv'))
    cmd = [package/'EditorApp.exe','--backend','dx12','--scene','assets/scenes/'+terrain+'.scene',
           '--no-splash','--profile-dump',folder/'profile.csv','--headless-size',1280,720,
           '--exit-after-frame',n,'--headless-camera',*pose[:3],'--headless-pitch',pose[3],'--headless-pivot',pose[4],*flags]
    if diagnostics:
        cmd+=['--dred','--debug-layer']
    if shots:
        cmd+=['--capture-dir',folder]
    if script:
        (folder/'actions.json').write_text(json.dumps(script,indent=2))
        cmd+=['--terrain-script',folder/'actions.json']
    cmd=list(map(str,cmd))
    meta=dict(command=cmd,scene=terrain,env={k:v for k,v in env.items() if k.startswith('ISOLITH_')},
              trace=trace,revision=json.loads((package/'config/build.json').read_text())['commit'],
              sha256=hashlib.sha256((package/'EditorDx12.exe').read_bytes()).hexdigest())
    print('Starting',folder,flush=True)
    start=time.monotonic()
    with (folder/'console.log').open('wb') as f:
        rc=subprocess.run(cmd,cwd=package,env=env,stdout=f,stderr=f,timeout=420).returncode
    meta.update(seconds=time.monotonic()-start,code=rc)
    (folder/'run.json').write_text(json.dumps(meta,indent=2))
    shutil.copyfile(package/'logs/engine.log',folder/'engine.log')
    log=(folder/'engine.log').read_text(encoding='utf-8-sig',errors='replace')
    if rc or 'Frame limit reached' not in log or 'DX12 Compute |' not in log or any(
            x in log for x in ('[critical]','[error]','ok=false','device removed')):
        raise RuntimeError(f'Check {folder} exit {rc}')
    perf=parse_events(folder/'profile.csv.frames.csv',32)
    (folder/'times.json').write_text(json.dumps(perf,indent=2))
    print(key,trace,round(meta['seconds'],1),{k:round(perf[k]['median'],2) for k in ('CPU total','GPU frame')},flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('package',type=Path)
    ap.add_argument('output',type=Path)
    ap.add_argument('mode',choices=['off','time','full','legacy'])
    ap.add_argument('cases',nargs='*')
    ap.add_argument('--shots',action='store_true')
    ap.add_argument('--diagnostics',action='store_true')
    ap.add_argument('--set',dest='settings',nargs=2,action='append',default=[],metavar=('OPTION','VALUE'))
    a=ap.parse_args()
    for case in a.cases or cases:
        run(a.package.resolve(),a.output.resolve()/case,case,a.mode,a.shots,
            {'ISOLITH_'+k:v for k,v in a.settings},a.diagnostics)

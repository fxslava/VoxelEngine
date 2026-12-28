"""Replay diagnostic camera scripts, with separate art and integrated controls."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
from shadow821 import CASES, script

def capture(package, out, key, settle, plane=False):
    name=key.split('-')[0]
    scene,pose=CASES[name]
    integrated='-uma' in key
    actions=script(name,settle,2 if integrated else 4)
    out.mkdir(parents=True)
    (out/'actions.json').write_text(json.dumps(actions,indent=2))
    env={k:v for k,v in os.environ.items() if not k.startswith('ISOLITH_')}
    env.update(APPDATA=str(out/'prefs'),LOCALAPPDATA=str(out/'prefs'),
               ISOLITH_PROFILE='integrated',ISOLITH_MESH_MIB='512')
    if plane:
        env['ISOLITH_SHADOW_PLANE']='1'
    if key.endswith('-near'):
        env['ISOLITH_SHADOW_NEAR_M']='60'
    if not integrated:
        env['ISOLITH_QUALITY']='2'
    if name!='contact':
        env['ISOLITH_PRESET']='9' if name in ('mountain','lip') else '1'
    cmd=list(map(str,[package/'EditorApp.exe','--backend','dx12','--scene','assets/scenes/'+scene+'.scene',
        '--no-splash','--profile-dump',out/'profile.csv','--headless-size',1280,720,
        '--exit-after-frame',actions[-1]['atFrame']+5,'--headless-camera',*pose[:3],
        '--headless-pitch',pose[3],'--headless-pivot',pose[4],'--terrain-script',out/'actions.json','--capture-dir',out]))
    print('Starting',key,flush=True)
    with (out/'console.log').open('wb') as f:
        rc=subprocess.run(cmd,cwd=package,env=env,stdout=f,stderr=f,timeout=420).returncode
    shutil.copyfile(package/'logs/engine.log',out/'engine.log')
    data=json.loads((package/'config/build.json').read_text())
    data.update(command=cmd,env={k:v for k,v in env.items() if k.startswith('ISOLITH_')},code=rc)
    (out/'run.json').write_text(json.dumps(data,indent=2))
    log=(out/'engine.log').read_text(encoding='utf-8-sig',errors='replace')
    if rc or 'Frame limit reached' not in log or '[error]' in log:
        raise RuntimeError(f'Check {out} exit {rc}')
    print('Done',key,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('package',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('cases',nargs='*')
    p.add_argument('--settle',default=100,type=int)
    p.add_argument('--plane',action='store_true')
    args=p.parse_args()
    for case in args.cases or ['canyon','contact','mountain','far','contact-uma']:
        capture(args.package.resolve(),args.output.resolve()/case,case,args.settle,args.plane)

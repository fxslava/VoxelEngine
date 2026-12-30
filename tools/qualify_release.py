"""Production startup checks, run inside isolith_slot.ps1 benchmark."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess


def launch(runtime, output, scene, generator, mapped=False, launcher=None, custom=False):
    output.mkdir(parents=True, exist_ok=False)
    env={k:v for k,v in os.environ.items() if not k.startswith('ISOLITH_')}
    env.update(ISOLITH_VSYNC='0',APPDATA=str(output),LOCALAPPDATA=str(output),TEMP=str(output),TMP=str(output))
    vista=scene=='Mountain'
    if vista:
        env.update(ISOLITH_QUALITY='2',ISOLITH_CAMERA_LIGHT='0',ISOLITH_VG_ALLOCATOR='2',
                   ISOLITH_PROFILE='integrated')
    if mapped:
        env['ISOLITH_ASSET_MAP']=str(runtime/'assets.tsv')
    if generator=='P7a' and not launcher:
        env['ISOLITH_GEO_GENERATOR']=generator
    if custom:
        env.update(ISOLITH_GEO_BUDGET_US='1000',ISOLITH_MATERIAL_POOL_MIB='256')
    args=['--no-splash','--headless-size','1920','1080','--exit-after-frame','60',
          '--headless-camera','0','69.94','-30','--headless-pitch','0.30','--headless-pivot','6']
    if vista:
        actions=output/'night.json'
        actions.write_text(json.dumps([dict(op='lighting',environment=dict(preset=4,bounce=2),atFrame=32)]))
        args[args.index('--headless-camera')+1:]=['-105.47','32.24','17','--headless-pitch','.22','--headless-pivot','3',
                                                   '--terrain-script',str(actions)]
    if launcher:
        cmd=[os.environ['COMSPEC'],'/d','/c',str(runtime/(launcher+'.cmd')),*args]
    else:
        cmd=[str(runtime/'EditorApp.exe'),*args]
        if scene!='Mountain':
            cmd+=['--scene','assets/scenes/'+scene+'.scene']
    print('Opening',runtime,scene,generator,launcher,flush=True)
    with (output/'console.log').open('wb') as stream:
        result=subprocess.run(cmd,cwd=output if launcher else runtime,env=env,
                              stdout=stream,stderr=subprocess.STDOUT,timeout=150)
    logs=list(output.rglob('engine.log'))+[runtime/'logs/engine.log']
    log=next(p for p in logs if p.is_file()).read_bytes()
    (output/'engine.log').write_bytes(log)
    text=log.decode('utf-8-sig',errors='replace')
    required=['scene target pinned to 1920x1080',scene+'.scene',
              'syncInterval=0 presentFlags=0x200','frameLimiter=none',
              'shadows=2048x4 grid=256','[MaterialGPU] reduction=8 aggregate=true rawReadback=0 indirect=true',
              f'generator={generator} GPU=true policy=2 budget_us={1000 if custom else 600} slots={209664 if custom else 419328} tiling=8 tpp=0.5 refinement=3 phases=64',
              'Frame limit reached (60)','DX12 editor finished with status 0']
    if vista:
        required+=['[Meadow] tile=1024 levels=11','[VegetationMaterial] 62060544 bytes, 11 layers',
                   'compact=true mode=2','[Sky] 8920 catalog stars, 4096x2048 HDR, 13 mip levels',
                   'camera light=0','[Grass] chunks=','source=VVM']
    else:
        required+=['Loaded four editable Mountain fields','[Lighting] look=9','camera light=1']
    missing=[s for s in required if s not in text]
    errors=[s for s in text.splitlines() if '[error]' in s or '[critical]' in s or 'device removed' in s.lower()]
    if re.search(r'[/\\]Slots[/\\]S0[3678][/\\]',text,re.I):
        errors.append('Dependency on evaluation slot')
    if re.search(r'\[warning\].*\[(Distribution|Meadow|Sky)\]',text):
        errors.append('Unresolved Vista input')
    if not re.search(r'GPU 60 \| pages \d+ vertices \d+ drawn [1-9]\d* in [1-9]\d* draws overflow 0',text):
        missing.append('frame 60 terrain')
    record=dict(scene=scene,generator=generator,custom=custom,launcher=launcher,exit=result.returncode,
                exe=hashlib.sha256((runtime/'EditorDx12.exe').read_bytes()).hexdigest(),
                missing=missing,errors=errors,log=hashlib.sha256(log).hexdigest())
    (output/'result.json').write_text(json.dumps(record,indent=2))
    if result.returncode or missing or errors:
        raise RuntimeError(record)
    print('Verified',output,flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('runtime',type=Path)
    a.add_argument('output',type=Path)
    a.add_argument('--mapped',action='store_true')
    a.add_argument('--scene',choices=['Mountain','MountainCaves'],default='Mountain')
    a.add_argument('--generator',choices=['P7a','P14b'],default='P14b')
    a.add_argument('--custom',action='store_true')
    a.add_argument('--launcher')
    opt=a.parse_args()
    launch(opt.runtime.resolve(),opt.output.resolve(),opt.scene,opt.generator,opt.mapped,opt.launcher,opt.custom)

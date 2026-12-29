"""Visual playbacks only. Run through demo.ps1 under the lease and adapter lock."""
import argparse
import datetime
import json
import os
from pathlib import Path
import subprocess

from flight import HERE, certify, configure, deploy, nodes, route

STRATEGIES=('MotionAdaptive','CoverageFirst','ProximityFirst')
ORDER=[(name,p) for name in ('P14b','P7a') for p in STRATEGIES]


def prepare(base,folder,index):
    name,policy=ORDER[index-1]
    title=f'{index} / 6     {name}    |    {chr(65+(index-1)%3)}   {policy}'
    runtime=folder/f'{index}-{name}-{policy}'
    exe=Path('out/dev/src/editor/EditorDx12.exe').resolve()
    deploy(runtime,base,name,exe)
    pose,signature=certify(base,runtime)
    if route.sha(runtime/'EditorDx12.exe')!=route.sha(exe):
        raise RuntimeError('Stale visual runtime')
    source=runtime/'shaders'
    for f in (base/name).glob('geo*.hlsl*'):
        assert route.sha(source/f.name)==route.sha(f)
    for f in ('geoPlan.hlsl','geoPublish.hlsl','w6Feedback.hlsl'):
        assert route.sha(source/f)==route.sha(Path('src/shaders')/f)
    assert 'W6_DEMO_COVERAGE' in (source/'w6Feedback.hlsl').read_text(encoding='utf-8-sig')
    path=runtime/'flight.bin'
    path.write_bytes(nodes().tobytes())
    prefs=runtime/'private'
    prefs.mkdir()
    env={k:v for k,v in os.environ.items() if not k.startswith('ISOLITH_')}
    configure(HERE.parent/'uhd630',512,.5,4096)
    env.update({k:v for k,v in os.environ.items() if k.startswith(('ISOLITH_GEO_','ISOLITH_MATERIAL_'))
                or k in ('ISOLITH_INDIRECTION_MIB','ISOLITH_MATERIALS')})
    env.update(APPDATA=str(prefs),LOCALAPPDATA=str(prefs),TMP=str(prefs),TEMP=str(prefs),
        ISOLITH_ASSET_MAP=str(runtime/'assets.tsv'),ISOLITH_PRESET='9',ISOLITH_QUALITY='2',
        ISOLITH_CAMERA_LIGHT='1',ISOLITH_MASK_MODE='0',ISOLITH_MASK_TOLERANCE='1.0',
        ISOLITH_VSYNC='0',ISOLITH_FIXED_REPLAY='1',ISOLITH_EV='0',ISOLITH_GRASS_MODE='0',
        ISOLITH_GRASS_REAL='0',ISOLITH_GEO_FLIGHT=str(path),ISOLITH_GEO_DEMO=title,
        ISOLITH_GEO_GENERATOR=name,ISOLITH_GEO_STRATEGY=policy,ISOLITH_GEO_BUDGET_US='600',ISOLITH_GEO_REDUCTION='8',
        ISOLITH_GEO_GPU='1',ISOLITH_GEO_AGGREGATE='1',ISOLITH_MATERIAL_FEEDBACK_SHIFT='3',
        ISOLITH_MATERIAL_COVERAGE='0')
    assert not any(k.endswith(('_TRACE','_DISTANCE','_HEATMAP','_AUDIT','_PROFILE')) for k in env if k.startswith('ISOLITH_'))
    cmd=list(map(str,[runtime/'EditorApp.exe','--backend','dx12','--scene','assets/scenes/Mountain.scene',
              '--no-splash','--headless-size',1920,1080,'--exit-after-frame',20000,
              '--headless-camera',*pose[:3],'--headless-pitch',pose[3],'--headless-pivot',pose[4]]))
    record=dict(sequence=index,generator=name,policy=policy,exe=route.sha(exe),
        camera_sha256=signature,flight_sha256=route.sha(path),generator_sha256=route.sha(source/'geoGenerator.hlsli'))
    return runtime,cmd,env,record


def play(base,selected):
    for k in list(os.environ):
        if k.startswith('ISOLITH_'):
            os.environ.pop(k)
    output=base/'demos'/datetime.datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    print(output,flush=True)
    jobs=[prepare(base,output,i) for i in selected]
    assert len({j[3]['flight_sha256'] for j in jobs})==1
    assert len({j[3]['exe'] for j in jobs})==1
    assert len({j[3]['generator_sha256'] for j in jobs})==len({j[3]['generator'] for j in jobs})
    for runtime,cmd,env,record in jobs:
        print('Playing',env['ISOLITH_GEO_DEMO'],flush=True)
        started=datetime.datetime.now().isoformat(timespec='seconds')
        result=subprocess.run(cmd,cwd=runtime,env=env)
        log=(runtime/'logs/engine.log').read_text(encoding='utf-8-sig',errors='replace')
        visual=[s for s in log.splitlines() if '[Visual]' in s]
        record.update(start=started,end=datetime.datetime.now().isoformat(timespec='seconds'),
            exitCode=result.returncode,visual=visual,log_sha256=route.sha(runtime/'logs/engine.log'))
        with (output/'playbacks.jsonl').open('a',encoding='utf-8') as f:
            print(json.dumps(record),file=f)
        print(*visual,sep='\n',flush=True)
        if result.returncode or not all(k in log for k in ('Frame limit reached','[Visual] Flight',
            '[Visual] Recovery','scene target pinned to 1920x1080','syncInterval=0 presentFlags=0x200',
            'frameLimiter=none','[MaterialGPU] reduction=8 aggregate=true rawReadback=0 indirect=true')):
            raise RuntimeError(f'Playback did not finish normally. No automatic replay. See {runtime}')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base',type=Path)
    parser.add_argument('choice',type=int,choices=range(7))
    args=parser.parse_args()
    play(args.base.resolve(),[args.choice] if args.choice else range(1,7))

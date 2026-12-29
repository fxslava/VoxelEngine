"""Run one wall-clock flight per selected case under the slot benchmark lock."""
from pathlib import Path
import argparse
import json
import os
import numpy as np
from adaptive_run import deploy, run, configure, HERE, route

POLICIES = ('Legacy', 'ProximityFirst', 'CoverageFirst', 'MotionAdaptive')
SCREEN = [('P14b',1920,p) for p in (POLICIES[2],POLICIES[0],POLICIES[3],POLICIES[1])]


def nodes():
    return np.array(route.corrected_eyes()[23:], dtype='<f4')


def certify(base,runtime):
    points=nodes().tolist()
    pose=[*points[0],.65,6]
    signature=route.require_validated(base,'Mountain',pose,route.commands(100,points[1:]),170,runtime=runtime)
    return pose,signature


def label(name,width,policy):
    return f'{name}-{width}-{policy}'


def launch(base,name,width,policy):
    output=base/'flight'
    output.mkdir(exist_ok=True)
    tag=label(name,width,policy)
    folder=output/tag
    runtime=output/(tag+'-runtime')
    exe=Path('out/dev/src/editor/EditorDx12.exe').resolve()
    if not runtime.exists():
        deploy(runtime,base,name,exe)
    if route.sha(runtime/'EditorDx12.exe')!=route.sha(exe):
        raise ValueError(f'Stale executable for {tag}')
    for src in (base/name).glob('geo*.hlsl*'):
        if src.read_bytes()!=(runtime/'shaders'/src.name).read_bytes():
            raise ValueError(f'Generator mismatch for {tag}')
    pose,signature=certify(base,runtime)
    for k in list(os.environ):
        if k.startswith('ISOLITH_'):
            os.environ.pop(k)
    configure(HERE.parent/'uhd630',512,.5,4096)
    path=output/(tag+'.bin')
    os.environ.update(ISOLITH_GEO_FLIGHT=str(path),ISOLITH_VSYNC='0',ISOLITH_GEO_GPU='1',
        ISOLITH_GEO_STRATEGY=policy,ISOLITH_GEO_BUDGET_US='600',ISOLITH_GEO_DISTANCE='1',
        ISOLITH_GEO_AGGREGATE='1',ISOLITH_MATERIAL_FEEDBACK_SHIFT='3',ISOLITH_GEO_REDUCTION='8')
    if not (folder/'run.json').exists():
        path.write_bytes(nodes().tobytes())
        if not run(runtime,folder,'assets/scenes/Mountain.scene',20000,pose,trace=True,
                   size=(width,width*9//16)):
            raise RuntimeError(folder)
    verify(base,name,width,policy)
    print(tag,signature,flush=True)


def verify(base,name,width,policy):
    folder=base/'flight'/label(name,width,policy)
    r=json.loads((folder/'run.json').read_text())
    cmd,env=r['command'],r['env']
    runtime=Path(cmd[0]).parent
    pose,signature=certify(base,runtime)
    settings=dict(GEO_STRATEGY=policy,GEO_AGGREGATE='1',GEO_BUDGET_US='600',GEO_GPU='1',
        MATERIAL_FEEDBACK_SHIFT='3',GEO_REDUCTION='8',GEO_DISTANCE='1',MATERIAL_COVERAGE='1',
        GEO_REFINEMENT='3',GEO_TEXELS='0.5',MATERIAL_POOL_MIB='512',GEO_TILING='8',
        VSYNC='0',QUALITY='2',PRESET='9',FIXED_REPLAY='1')
    assert all(env['ISOLITH_'+k]==v for k,v in settings.items())
    path=Path(env['ISOLITH_GEO_FLIGHT'])
    assert r['ok'] and path.read_bytes()==nodes().tobytes()
    assert cmd[cmd.index('--scene')+1]=='assets/scenes/Mountain.scene'
    assert not {'--terrain-script','--capture-dir'}.intersection(cmd)
    assert not {'ISOLITH_GEO_TICK_US','ISOLITH_TURN_TEST','ISOLITH_GEO_POLICY_FILE'}.intersection(env)
    log=(folder/'engine.log').read_text(encoding='utf-8-sig',errors='replace')
    for s in ('syncInterval=0 presentFlags=0x200','frameLimiter=none','RTX 5070',
              '[MaterialGPU] reduction=8 aggregate=true rawReadback=0 indirect=true',
              'camera collision requested=false',f'scene target pinned to {width}x{width*9//16}'):
        assert s in log,(s,folder)
    assert r['exe']==route.sha(runtime/'EditorDx12.exe')
    for src in (base/name).glob('geo*.hlsl*'):
        assert src.read_bytes()==(runtime/'shaders'/src.name).read_bytes()
    return folder,path,signature,r


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base',type=Path)
    parser.add_argument('--finalists',nargs='+',choices=POLICIES)
    args=parser.parse_args()
    cases=SCREEN if not args.finalists else [(g,w,p) for g,w in
        [('P7a',1920),('P14b',2560),('P7a',2560)] for p in args.finalists]
    for case in cases:
        launch(args.base.resolve(),*case)

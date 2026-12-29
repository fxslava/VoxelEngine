"""Matched schedulers. Only invoke from the assigned slot's benchmark block."""
import argparse
import json
import os
from pathlib import Path
import random

from private_runtime import deploy
from validation import route
from w9_run import run
from w121_replay import configure

HERE = Path(__file__).resolve().parent
POLICIES = ('control','proximity','hybrid')
GEN = ('P7a','P14b')
FRAMES = [13,45,63,76,125,224]
SCENE = 'Mountain'
STILL = 224


def events(visual):
    if not visual:
        return route.actions(STILL), STILL+84+5
    flight = route.actions(16,False)
    back = list(reversed([route.pose[:3]]+[a['eye'] for a in flight][:-1]))
    actions = [dict(op='capture',atFrame=i-1,label='stage'+str(i)) for i in (13,63,76)]
    actions += flight + route.commands(88,back)
    actions.append(dict(op='voxel',atFrame=145,dabs=[
        dict(tool='subtract',center=[0,68.9,-27],radius=2,strength=1)]))
    return sorted(actions,key=lambda a:a['atFrame']),224


def cases():
    rng = random.Random(507012)
    for visual,budget in [(False,4096),(True,4096),(False,16384)]:
        for policy in rng.sample(POLICIES,3):
            for name in rng.sample(GEN,2):
                yield name,policy,budget,visual


def path(root,name,policy,budget,visual):
    return root/('gallery' if visual else 'timed')/f'{name}-{policy}-{budget}'


def verify(folder,visual,name,policy,budget):
    script,end = events(visual)
    route.verify_replay(folder,route.pose,script,turn=visual)
    receipt = json.loads((folder/'run.json').read_text())
    env = receipt['env']
    expected = dict(GEO_SCHEDULER=str(POLICIES.index(policy)),GEO_TEXELS='1',GEO_BATCH=str(budget),
        MATERIAL_POOL_MIB='512',GEO_DISTANCE='1',GEO_RETAIN='1',GEO_TILING='8',GEO_REFINEMENT='5',
        VSYNC='0',MATERIAL_COVERAGE='1',MATERIAL_WIDE='1',MATERIAL_FEEDBACK_SHIFT='3')
    assert all(env['ISOLITH_'+k]==v for k,v in expected.items())
    assert ('--capture-dir' in receipt['command']) == visual
    assert receipt['command'][receipt['command'].index('--scene')+1]=='assets/scenes/'+SCENE+'.scene'
    log = (folder/'engine.log').read_text(encoding='utf-8-sig',errors='replace')
    assert all(s in log for s in ['Loaded four editable','RTX 5070','syncInterval=0 presentFlags=0x200','frameLimiter=none'])
    if visual:
        assert 'voxel ok=true' in log
        for i in FRAMES:
            assert (folder/f'frame-{i}.png').is_file(),i
    assert (folder/'materials.csv.bands.csv').stat().st_size>0
    return receipt


def launch(base,root,name,policy,budget,visual):
    folder = path(root,name,policy,budget,visual)
    runtime = folder.parent/(folder.name+'-runtime')
    exe = root/'instrument'/'EditorDx12.exe'
    if not runtime.exists():
        deploy(runtime,base,name,exe)
    if route.sha(runtime/'EditorDx12.exe') != route.sha(exe):
        raise RuntimeError(f'Stale executable in {runtime}')
    for src in (base/name).glob('geo*.hlsl*'):
        if src.read_bytes()!=(runtime/'shaders'/src.name).read_bytes():
            raise RuntimeError(f'Wrong generator {src.name}')
    script,end = events(visual)
    signature = route.require_validated(base,SCENE,route.pose,script,end,runtime=runtime)
    for key in list(os.environ):
        if key.startswith(('ISOLITH_GEO_','ISOLITH_MATERIAL_','ISOLITH_TURN_')):
            os.environ.pop(key)
    configure(HERE.parent/'uhd630',512,1,budget)
    os.environ.update(ISOLITH_VSYNC='0',ISOLITH_GEO_SCHEDULER=str(POLICIES.index(policy)),
                      ISOLITH_GEO_CHAINS='1',ISOLITH_GEO_DISTANCE='1')
    if visual:
        os.environ.update(ISOLITH_TURN_TEST='1',ISOLITH_GEO_HEATMAP=','.join(map(str,FRAMES)))
    if not (folder/'run.json').exists():
        if not run(runtime,folder,'assets/scenes/'+SCENE+'.scene',end,route.pose,
                   script=script,trace=True,shots=visual):
            raise RuntimeError(folder)
    receipt = verify(folder,visual,name,policy,budget)
    assert receipt['exe']==route.sha(exe)
    print(signature,folder,receipt['seconds'],flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('base',type=Path)
    cli.add_argument('root',type=Path)
    cli.add_argument('--pilot',action='store_true')
    args = cli.parse_args()
    for case in ([('P7a','hybrid',4096,True)] if args.pilot else cases()):
        launch(args.base.resolve(),args.root.resolve(),*case)

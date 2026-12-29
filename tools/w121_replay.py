"""Native DX12 Mountain study. Run from integration under the slot benchmark lock."""
import argparse
import json
import math
import os
from pathlib import Path
from w9_run import run
from w111_run import shot
from w12_tiling import POSES

RUNTIME = Path("out/dev/src/editor").resolve()
BUDGETS = [2048, 4096, 8192, 0, 1024, 512]
PROFILES = [(256, .5), (512, 1), (256, 1), (512, .5)]


def configure(root, pool, target, budget):
    os.environ.pop('ISOLITH_GEO_MOVING_BATCH',None)
    os.environ.setdefault('ISOLITH_GEO_GPU','0')  # Historical CPU control
    os.environ['ISOLITH_GEO_RETAIN']='1'
    os.environ.update(ISOLITH_GEO_FIELDS=str(root/'fields/granite/Mountain.vvf'),
        ISOLITH_MATERIALS='1', ISOLITH_GEO_ENABLE='1', ISOLITH_GEO_EVAL='1',
        ISOLITH_GEO_BATCH=str(budget), ISOLITH_GEO_GRANITE='1',
        ISOLITH_GRASS_MODE='0', ISOLITH_GRASS_PROFILE='1', ISOLITH_MATERIAL_COVERAGE='1',
        ISOLITH_GEO_TILING='8', ISOLITH_GEO_OCTAVES='20', ISOLITH_GEO_AUTOMATIC='1',
        ISOLITH_GEO_REFINEMENT='5' if target==1 else '3', ISOLITH_GEO_TEXELS=str(target),
        ISOLITH_GEO_LOD_BIAS='0', ISOLITH_MATERIAL_POOL_MIB=str(pool), ISOLITH_MATERIAL_CHUNK='4',
        ISOLITH_INDIRECTION_MIB='64', ISOLITH_MATERIAL_FEEDBACK_SHIFT='3' if target==1 else '2',
        ISOLITH_MATERIAL_WIDE='1')


def replay(folder, frames, pose, actions=None, shots=False):
    if (folder/'run.json').is_file() and json.loads((folder/'run.json').read_text())['ok']:
        return
    if not run(RUNTIME, folder, 'assets/scenes/Mountain.scene', frames, pose,
               script=actions, shots=shots, trace=True):
        raise RuntimeError(folder)


def sweep(root, legacy):
    for budget in ([2048] if legacy else BUDGETS):
        for pool, target in PROFILES:
            configure(root, pool, target, budget)
            name = f"{pool}-{int(target*10)}-{budget}"
            # Preserve the first fixed window and follow it with the same
            # 24 camera moves, then return to the exact original pose.
            dwell = max(100 if target==.5 else 115,
                        50 + math.ceil((120000 if target==.5 else 325000)/(budget or 1000000)))
            # The stock profiler wraps at 384 rows. Keep its absolute-clock
            # event stream on long runs to retain the first frames as well.
            if dwell+52>384:
                os.environ['ISOLITH_GRASS_PIPELINE']='1'
            else:
                os.environ.pop('ISOLITH_GRASS_PIPELINE',None)
            x,y,z,pitch,pivot = POSES['Close']
            route = [dict(op='teleport',atFrame=dwell+i,eye=[x+.14*min(i+1,23-i),y,z])
                     for i in range(24)]
            folder=root/('legacy' if legacy else 'sweep')/name
            replay(folder, dwell+52, [x,y,z,pitch,pivot], route)


def capture(root, name, pose, views, *, dwell=95, extra=()):
    actions = []
    for i, (view,label) in enumerate(views.items()):
        t=dwell+4*i
        actions.extend([dict(op='geology',atFrame=t,view=view),shot(t+2,label)])
    actions.extend(extra)
    actions.sort(key=lambda c:c['atFrame'])
    replay(root/name, actions[-1]['atFrame']+4, pose, actions, True)


def views(root, legacy=False):
    configure(root,512,.5,2048 if legacy else 4096)
    folder=root/('before' if legacy else 'views')
    overview = [0,2750,-3,1.5697,2500]
    detail = {0:'lit', 18:'weights'} if legacy else {0:'lit',29:'weights',30:'dominant',
                31:'bedrock',32:'granite',33:'talus',34:'sand',35:'gravel',36:'palette'}
    capture(folder,'mountain',overview,detail,dwell=112)
    mixed=[119.140625,22.99687767+3.2*math.sin(1.15),-521.484375-3.2*math.cos(1.15),1.15,3.2]
    capture(folder,'mixed',mixed,detail,dwell=112)
    if legacy:
        return
    sites=json.loads((root/'fields/sites.json').read_text())['sites']
    for name,site in sites.items():
        x,y,z=site['xyz']
        pitch=1.15
        def eye(distance):
            return [x,y+distance*math.sin(pitch),z-distance*math.cos(pitch)]
        away=[dict(op='geology',atFrame=137,view=0),dict(op='teleport',atFrame=138,eye=eye(42)),
              shot(223,'intermediate'),dict(op='geology',atFrame=225,view=30),shot(228,'context')]
        capture(folder,name,[*eye(3.2),pitch,3.2],detail,dwell=96,extra=away)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('cases',nargs='+',choices=['legacy','before','sweep','views'])
    args=p.parse_args()
    for case in args.cases:
        (views if case in ('before','views') else sweep)(args.out.resolve(),case in ('before','legacy'))

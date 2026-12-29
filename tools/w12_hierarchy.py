"""Native 8x indirection experiments. Use fresh folders under the adapter lock."""
import argparse
import os
from pathlib import Path
from w9_run import run
from w111_run import shot
from w12_residency import route
from w12_tiling import POSES

def capture(root,fields,name):
    # edge, physical MiB, finest refinement, texels/pixel, scene, camera, dwell
    base=(8,256,3,.50,'Mountain',POSES['Close'],105)
    cases={'edge'+str(e):(e,*base[1:]) for e in [0,4,8,16]}
    cases.update({'pool'+str(b):(8,b,*base[2:]) for b in [64,128,512]})
    cases.update({'r'+str(r):(8,256,r,*base[3:]) for r in [2,4,5]})
    cases.update({
        'eye':(8,256,3,.5,'Mountain',POSES['Eye'],105),
        'steep':(8,256,3,.5,'Mountain',POSES['Steep'],105),
        'cave':(8,256,3,.5,'MountainCaves',[468,14.4,-349,.27,6],105),
        'target':(4,512,5,1.,'Mountain',POSES['Close'],196),
        'extreme':(4,256,5,.75,'Mountain',[0,69.1,-28.9,.30,6],142),
        'flight':(8,256,3,.5,'Mountain',[-250,215,-290,.5,40],206)})
    edge,mib,refine,texels,scene,pose,dwell=cases[name]
    os.environ.update(ISOLITH_GEO_FIELDS=str(fields.resolve()),ISOLITH_MATERIALS='1',
        ISOLITH_GEO_ENABLE='1',ISOLITH_GEO_EVAL='1',ISOLITH_GEO_BATCH='2048',
        ISOLITH_GRASS_MODE='0',ISOLITH_GRASS_PROFILE='1',ISOLITH_MATERIAL_COVERAGE='1',
        ISOLITH_GEO_TILING='8',ISOLITH_GEO_OCTAVES='20',ISOLITH_GEO_AUTOMATIC='1',
        ISOLITH_GEO_REFINEMENT=str(refine),ISOLITH_GEO_TEXELS=str(texels),ISOLITH_GEO_LOD_BIAS='0',
        ISOLITH_MATERIAL_POOL_MIB=str(mib),ISOLITH_MATERIAL_CHUNK=str(edge),
        ISOLITH_INDIRECTION_MIB='64',ISOLITH_MATERIAL_FEEDBACK_SHIFT='3' if texels>=1 else '2',ISOLITH_MATERIAL_WIDE='1')
    actions=[]
    if name=='flight':
        actions=route()+[shot(89,'excavated'),shot(44,'flying')]
        actions.sort(key=lambda c:c['atFrame'])
    for i,(label,view) in enumerate(zip(['lit','requested','resolved','density','chunks','parent'],[0,24,25,26,27,28])):
        t=dwell+4*i
        actions.extend([dict(op='geology',atFrame=t,view=view),shot(t+2,label)])
    if not run(Path('out/dev/src/editor').resolve(),root/name,f'assets/scenes/{scene}.scene',
               dwell+26,pose,script=actions,shots=True,trace=True):
        raise SystemExit(1)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--fields',required=True,type=Path)
    p.add_argument('--cases',required=True,nargs='+')
    a=p.parse_args()
    for case in a.cases:
        capture(a.out.resolve(),a.fields,case)

"""Run from an asset-resolved development checkout inside an adapter lease."""
import argparse, os, json
from pathlib import Path
from w9_run import run
from w111_run import shot

poses={'Mountain':[[-99.609375,143.63,-396.484375,.38,6],[-105,172,-425,.5,40],[0,300,-420,.57,215]],
       'MountainCaves':[[468,14.4,-349,.27,6],[468,32,-349,.8,30],[468,155,-482,.65,147]]}

def route(views):
    script=[]
    for i,(label,options) in enumerate(views):
        t=65+i*5
        script.extend([dict(op='geology',atFrame=t,**options),shot(t+3,label)])
    return script,t+6

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('--fields',type=Path,required=True)
    parser.add_argument('--scene',default='Mountain')
    parser.add_argument('--distance',type=int,default=0)
    parser.add_argument('--pose',type=float,nargs=5)
    parser.add_argument('--short',action='store_true')
    a=parser.parse_args()
    os.environ.update(ISOLITH_MATERIALS='1',ISOLITH_GEO_ENABLE='1',ISOLITH_GEO_EVAL='1',
        ISOLITH_GEO_FIELDS=str(a.fields.resolve()),ISOLITH_SECTION_TRACE='1',ISOLITH_GRASS_PROFILE='1',ISOLITH_GRASS_MODE='0')
    os.environ.setdefault('ISOLITH_GEO_BATCH','768')
    views=[('lit',dict(view=0)),('weights',dict(view=18)),('coverage',dict(view=21)),('pitch',dict(view=23))]
    if not a.short:
        views += [('albedo',dict(view=1)),('clay',dict(view=22)),('height',dict(view=4)),
                  ('geometry',dict(view=16)),('detail',dict(view=17)),('combined',dict(view=14)),
                  ('AO',dict(view=6)),('palette',dict(view=20)),('cell',dict(view=19)),
                  ('direct',dict(view=0,ao=0,normals=False,ambient=0)),('bump',dict(view=0,normals=True)),
                  ('ambient',dict(view=0,ambient=1)),('bumpAO',dict(view=0,ao=1)),('grazing',dict(view=0,azimuth=110))]
    script,length=route(views)
    pose=a.pose or poses[a.scene][a.distance]
    passed=run(Path('out/dev/src/editor').resolve(),a.out.resolve(),f'assets/scenes/{a.scene}.scene',
               length,pose,script=script,shots=True,trace=True)
    return 0 if passed else 1

if __name__=='__main__': raise SystemExit(main())

import json, os, sys, math
from pathlib import Path
from w121_replay import configure
from w9_run import run

root = Path(sys.argv[1])
sites = {k:v['xyz'] for k,v in json.loads((root.parent/'fields/sites.json').read_text())['sites'].items()}
sites.update(Mixed=[119.140625,22.99688,-521.484375], Excavated=[-44.921875,-5.078125,685.546875])
configure(root.parent,256,.5,2048)
os.environ['ISOLITH_GEO_CAPTURE']=str(root/'stream.bin')
actions=[]
for i,(label,(x,y,z)) in enumerate(sites.items()):
    eye=[x,y+3.2*math.sin(1.15),z-3.2*math.cos(1.15)]
    if not i:
        pose=[*eye,1.15,3.2]
    else:
        actions.append(dict(op='teleport',atFrame=i*36,eye=eye))
actions.append(dict(op='voxel',atFrame=266,dabs=[dict(tool='subtract',center=sites['Excavated'],radius=7,strength=1)]))
(root/'sites.json').write_text(json.dumps(sites))
if not run(root/'editor',root/'capture','assets/scenes/Mountain.scene',320,pose,script=actions,trace=True):
    raise RuntimeError('capture')

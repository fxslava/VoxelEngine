"""Mountain contact integration fixture, ISOLITH_CONTACT=nested, sweep 0,0,140 at 15 m/s."""
from mountain_gate import sample
from mountain_gallery import primitive,group,entrance,tunnel,cap
import json
from pathlib import Path
import sys

wall = (92,162,-255)
obstacle = (92,162,-330)
checks = [sample('passage',wall,0,0),sample('baked mouth',(92,162,-297),0,0),
          sample('wall beside passage',(102,162,-255),255,255),
          sample('old position',obstacle,0,0),sample('new position',(122,162,-330),255,255)]
actions = [sample('solid before',wall,255,255,atFrame=13),entrance,tunnel,
           primitive('Stop','Sphere',obstacle,radius=5),
           group('Gate','Stop'),sample('live stop',obstacle,255,255),
           sample('live passage',wall,0,0),cap('blocked',180),
           dict(op='transform',name='Gate',translate=[30,0,0]),*checks,
           cap('inside live passage',480),group('Passage','Mountain entrance','East passage'),
           dict(op='bake',name='Passage'),*checks,cap('inside baked passage',840)]
if __name__=='__main__':
    for name,data in [('contact',actions),('cold',checks)]:
        (Path(sys.argv[1])/(name+'.json')).write_text(json.dumps(data,indent=2))

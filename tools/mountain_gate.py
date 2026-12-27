"""Generate deterministic Mountain editor commands and check byte samples after each change."""
import json
from pathlib import Path
import sys

def sample(label,p,lo=0,hi=255,**kw):
    q=[round((v-o)*4096/2000) for v,o in zip(p,(-1000,-50,-1000))]
    x,y,z=q
    return dict(op='sample',label=label,key=[0,x//32,y//32,z//32],
                index=x%32+32*(z%32)+1024*(y%32),min=lo,max=hi,**kw)

a=(92,162,-297)
wall=(92,162,-287)
b=(99,162,-284)
c=(92,162,-255)
d=(106,162,-255)
e=(92,162,-267)
reopen=[
    sample('baked mouth',a,0,1),sample('fractional rim',wall,113,113),
    sample('second restored',b,245),sample('tunnel restored',c,245),
    sample('offset restored',d,245)]
commands=[
    sample('solid mouth',a,245,atFrame=25),
    sample('solid wall',wall,245),
    dict(op='primitive',shape='Sphere',name='Entrance',center=[92,162,-300],radius=13,blend=1,atFrame=46),
    sample('live mouth',a,0,1),sample('live rim',wall,113,113),
    dict(op='bake',name='Entrance',atFrame=86),
    sample('after bake',a,0,1),sample('after bake rim',wall,113,113),
    dict(op='sceneUndo'),sample('live again',a,0,1),dict(op='sceneRedo'),sample('rebaked',a,0,1),
    dict(op='primitive',shape='Sphere',name='Chamber',center=b,radius=10,blend=1,atFrame=126),
    sample('chamber',b,0,1),sample('breach',wall,0,1),
    dict(op='primitive',shape='Cylinder',name='Tunnel',center=[92,162,-241],height=126,radius=5.5,
         rotation=[1.570796327,0,0],blend=1,atFrame=211),
    sample('tunnel',c,0,1),sample('overlap',wall,0,1),
    dict(op='move',name='Chamber',center=[92,162,-262],atFrame=301),
    sample('second restored',b,245),sample('moved chamber',(99,162,-262),0,1),
    dict(op='move',name='Tunnel',center=[106,162,-241]),
    sample('moved tunnel',d,0,1), sample('closed tunnel',(92,162,-244),245),
    dict(op='delete',name='Tunnel'),sample('offset restored',d,245),
    sample('internal cavity',e,0,1),
    dict(op='teleport',eye=[92,162,-262]),
    dict(op='delete',name='Chamber',atFrame=541),dict(op='teleport',eye=[92,162,-350]),
    *reopen]
def settled(actions):
    # Allow cold file-backed Mountain to stream its camera coverage before
    # comparing silhouettes. Observe the actual submitted frame in engine.log.
    marks={2:('before',350),5:('sphere',465),12:('baked',580),15:('second',695),
           18:('tunnel',830),21:('moved',925),28:('interior',1140)}
    result=[]
    for i,action in enumerate(actions):
        if i in marks:
            label,frame=marks[i]
            result.append(dict(op='capture',label=label,atFrame=frame-1))
        result.append(action)
    return result

sculpt=[*reopen,dict(op='voxel',atFrame=126,layer=808,order=100,dabs=[
    dict(tool='add',center=a,radius=6,hardness=1,strength=0.75)]),
    sample('sculpted',a,190,191),
    dict(op='primitive',shape='Sphere',name='Sculpt cut',center=[92,162,-301],radius=5.5,blend=1,atFrame=211),
    sample('cut sculpt',a,0,1),
    dict(op='delete',name='Sculpt cut',atFrame=301),
    sample('restored sculpt',a,190,191),dict(op='undo'),sample('undo sculpt',a,0,1)]
if __name__=='__main__':
    dest=Path(sys.argv[1])
    for name,data in [('gate',settled(commands)),('reopen',reopen),('sculpt',sculpt)]:
        (dest/(name+'.json')).write_text(json.dumps(data,indent=2))


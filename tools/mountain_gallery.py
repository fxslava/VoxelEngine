"""Build the Mountain gallery through editor operations, then verify its saved density."""
from mountain_gate import sample
import json
from pathlib import Path
import sys

def primitive(name,shape,center,blend=0,**params):
    return dict(op='primitive',name=name,shape=shape,center=center,blend=blend,**params)

def cone(name,x,y,z,lo,hi,h,**params):
    return primitive(name,'Truncated Cone' if lo and hi else 'Cone',[x,y,z],
                     lowerRadius=lo,upperRadius=hi,height=h,**params)

def group(name,*members):
    return dict(op='group',members=members,name=name)

def cap(name,frame):
    return dict(op='capture',label=name,atFrame=frame-1)

def position(z):
    return dict(op='teleport',eye=[92,162,z])

entrance=primitive('Mountain entrance','Sphere',[92,162,-300],1,radius=13)
tunnel=primitive('East passage','Cylinder',[92,162,-241],1,radius=5.5,height=126,rotation=[1.570796327,0,0])
room=primitive('Gallery','Box',[92,162,-266],4,extents=[38,21,41],smooth=1.6)
formations=[cone('Spire',83,157,-265,4.7,0,14),cone('Pendant',99,167,-263,0,4.1,14),
            cone('Column',105,162,-255,3.8,2.4,24),
            cone('Needle',88,166,-252,0,2.8,16),
            cone('Fang',102,155,-267,3.3,0,10),
            cone('Short spire',86,154,-260,2.2,0,8),
            cone('West column',78,162,-257,3,4,24)]
checks=[sample('tunnel',(92,162,-225),0,1),sample('room',(81,162,-274),0,1),
        sample('spire',(84,154,-265),245),sample('pendant',(100,169,-263),245)]
cut=primitive('Side alcove','Sphere',[109,161,-265],1,radius=7)
extra=cone('Garden spire',97,155,-255,3.7,0,10)
extra2=cone('Dripstone',87,169,-271,0,2.45,10)
live=[sample('alcove',(113,161,-265),0,1),sample('new spire',(97,154,-255),245)]
demo=[
    cap('pristine',320),entrance,dict(op='selectAt',name='Mountain entrance',atFrame=365),
    cap('entrance',410),tunnel,cap('tunnel',510),room,position(-284),cap('room',625),
    *formations,group('Minerals',*[obj['name'] for obj in formations]),
    dict(op='transform',name='Minerals',translate=[1,0,0],rotation=[0,.03,0],scale=[1.02,1.02,1.02]),
    dict(op='sceneUndo'),dict(op='sceneRedo'),*checks,
    group('Excavation','Mountain entrance','East passage','Gallery','Minerals'),
    cap('live gallery',780),dict(op='bake',name='Excavation'),*checks,
    dict(op='sceneUndo'),*checks,dict(op='sceneRedo'),*checks,
    dict(op='layer',visible=False),sample('hidden room',(81,162,-274),245),
    dict(op='layer',visible=True,label='Excavation and formations',order=5),*checks,
    cap('baked gallery',930),
    dict(op='voxel',baked=True,dabs=[dict(tool='add',center=[90,151,-268],radius=3.5,strength=1,hardness=1)]),
    sample('floor detail',(90,153,-268),245),
    dict(op='voxel',baked=True,dabs=[dict(tool='smooth',center=[90,154,-268],radius=4,strength=.75)]),
    sample('smoothed floor',(90,153,-268),210),
    sample('before alcove',(113,161,-265),242,242),cut,extra,extra2,group('Young formations','Garden spire','Dripstone'),*live,
    cap('garden',1130),position(-350),cap('outside',1320),position(-284),
    cap('returned',1520),*checks,*live]
reopen=[*checks,*live,sample('smoothed floor',(90,153,-268),210),cap('reopened',350),
        dict(op='move',name='Side alcove',center=[119,161,-254]),
        sample('after moving',(113,161,-265),242,242),dict(op='sceneUndo'),*live]
# Exact lattice positions on the page boundary in empty air. At a shared
# zero level, smooth union/subtraction offsets the distance by -/+ k/4.
pitch=2000/4096
origin=[-1000+2240*pitch,-50+448*pitch,-1000+1280*pitch]
edge=[origin[0]+8*pitch,*origin[1:]]
def ball(name,blend,r=8):
    return primitive(name,'Sphere',origin,blend,radius=r*pitch,smooth=2*pitch)
mixed=[
    sample('empty',origin,0,0,atFrame=42),ball('Seed',0),
    sample('inside',origin,255,255),sample('edge',edge,127,127),
    ball('Ridge',3),sample('smooth union',edge,159,159),
    dict(op='delete',name='Ridge'),ball('Shell',4),
    sample('smooth difference',edge,95,95),dict(op='delete',name='Shell'),
    ball('Mask',2,5),sample('masked',edge,0,0),sample('kept',origin,255,255),
    sample('outside mask',(92,162,-255),0,0),dict(op='delete',name='Mask'),
    sample('terrain returned',(92,162,-255),255,255),
    dict(op='bake',name='Seed'),sample('first bake',edge,127,127),
    ball('Core',1,4),sample('hollow',origin,0,0),dict(op='bake',name='Core'),
    sample('second bake',origin,0,0),sample('retained rim',edge,127,127),
    dict(op='layer',visible=False),sample('lower layer',origin,255,255),
    dict(op='layer',visible=True),sample('upper layer',origin,0,0),
    dict(op='sceneUndo'),sample('undo to live',origin,0,0),
    dict(op='sceneRedo'),sample('redo to baked',origin,0,0),
    dict(op='layer',order=-1),sample('reordered',origin,255,255)]
if __name__=='__main__':
    dest=Path(sys.argv[1])
    for name,data in [('gallery',demo),('continue',reopen),('mixed',mixed)]:
        (dest/(name+'.json')).write_text(json.dumps(data,indent=2))

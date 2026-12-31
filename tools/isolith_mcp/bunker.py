"""Excavate and fit out a new scene from the stock Mountain using only public MCP tools."""
from argparse import ArgumentParser
from contextlib import contextmanager
import json
import math
from pathlib import Path
import shutil
import time

from client import Client
from steelwork import library, PALETTE

RUNTIME = Path(__file__).resolve().parents[2] / "out/dev/src/editor"
X, Y = -103., 33.25
ROOMS = [(-8,73,'Plant'),(8,73,'Stores'),(-8,85,'Maintenance'),(8,85,'Clinic'),(0,97,'Operations')]
SHOTS = [
    ('Entrance',(-2.2,3.15,44),(0,3.15,58),55),
    ('Spine',(-.81,1.72,68),(1,1.56,82),70),
    ('Operations',(-2.65,1.79,95.3),(.4,1.24,99.5),64),
]


def pt(x,y,z):
    return [X+x,Y+y,z]


def check(q, report):
    stations = [(0,z) for z in range(60,98,3)] + [(x,z) for x,z,_ in ROOMS]
    stations.extend((x,z) for x in (-3.15,3.15) for z in (73,85))
    hits = q("query", op="batch", queries=[
        dict(op="clearance", origin=pt(x,1.65,z), distance=7) for x,z in stations])["results"]
    report["circulation"] = [dict(x=x,z=z,**hit) for (x,z),hit in zip(stations,hits)]
    for row in report["circulation"]:
        if (row["z"]!=60 and row.get("height",0)<2.65) or abs(row["floor"]["position"][1]-Y)>.45:
            raise RuntimeError(f"Check clearance {row}")


@contextmanager
def free_flight(q):
    original=q('view')
    if original['contact']:
        q('view',op='set',contact=False)
    try:
        yield
    finally:
        q('view',op='set',contact=original['contact'],flySpeed=original['flySpeed'])


def capture(q, output, report):
    with free_flight(q):
        capture_views(q, output, report)


def capture_views(q, output, report):
    report['shots'] = {}
    for name,eye,target,fov in SHOTS:
        q('view',op='set',position=pt(*eye),target=pt(*target),fov=fov,
          cameraLight=0,simplified=False)
        q('status',op='wait',frame=q('status')['frame']+35,terrain=True,assets=True)
        actual=q('view')['position']
        if math.dist(actual,pt(*eye)) > .01:
            raise RuntimeError(f'{name} camera drifted to {actual}')
        report.setdefault('poses',{})[name]=actual
        samples = []
        for _ in range(5):
            samples.append(q('status'))
        report['shots'][name] = samples
        path=q('view',op='capture',name=name)['path']
        shutil.copyfile(path,output/(name+'.png'))
        print(name,path,flush=True)


def build(q, name, output, report):
    kit=library(RUNTIME)
    key='assets/terran/inventory.json'
    inventory=RUNTIME/key
    if not inventory.is_file():
        inputs=json.loads((RUNTIME/'inputs.json').read_text(encoding='utf-8'))
        inventory=Path(inputs['assets'][key]['source'])
    props=json.loads(inventory.read_text(encoding='utf-8'))
    scene=q('scene')
    if scene['dirty'] or scene['path']!='assets/scenes/Mountain.scene':
        raise ValueError('Start a clean Mountain editor')
    report['site']=q('query',op='batch',queries=[
        dict(op='height',origin=pt(x,55,z),distance=100) for x in (-8,0,8) for z in (52,58,66,73,85,97)])['results']
    t=time.monotonic()
    op=q('scene',op='create',path=name,**{'from':'current'})
    report['new']=q('scene',op='wait',operation=op['operation'])
    report['fork_s']=time.monotonic()-t
    print('Fork',report['new'],flush=True)
    for row in q('get',op='distributions')['items']:
        if not row['exterior']:
            q('set',op='distribution',id=row['id'],exterior=True)
    report['vegetation']=q('get',op='distributions')
    start=q('status')
    q('stroke',op='subtract',path=[pt(4.6,1,55.8),pt(4.6,1.9,57.4)],
      radius=1.35,strength=1.1,spacing=.28)
    report['sculpt']=q('status',op='wait',terrain=True,frame=start['frame']+3)
    report['brush']=q('get',op='brush')
    print('Apron',report['brush'],flush=True)

    def batch(label,commands):
        response=q('history',op='batch',name=label,commands=commands)['results']
        print(label,len(response),flush=True)
        return response

    def cut(label,x,z,w,d,h=4.55,base=-.25):
        return dict(tool='create',args=dict(op='box',name=label,position=pt(x,base+h/2,z),
                    size=[w,h,d],csg='subtract',cornerRadius=.34))
    cuts=[cut('Recessed forecourt',0,53.35,10.4,11.4,7.5,-.32),
          cut('Main gallery',0,75,4.9,39.5),cut('Security lock',0,63,6.65,7.2)]
    for x,z,room in ROOMS:
        cuts.append(cut(room,x,z,8.9 if x else 11,8.9,4.85))
        if x:
            cuts.append(cut(room+' threshold',x*.375,z,3.8,3.25,3.52))
    report['cuts']=batch('Excavate station',cuts)
    q('history',op='undo')
    assert q('get',op='list',name='Main gallery')['total']==0
    q('history',op='redo')
    q('status',op='wait',terrain=True,frame=q('status')['frame']+10)
    check(q,report)
    report['imports']={}
    def load(path):
        item=q('asset',op='import',path=path,solid=False,**{'async':True})
        while item['state']!='ready':
            item=q('asset',op='info',id=item['id'])
        report['imports'][path]=item
        return item['id']

    cube=load("assets/steel/unit.obj")
    parts={k:[(finish,load(file)) for finish,file in files] for k,files in kit.items()}
    objects={row['id']:(row,load(row['path'])) for row in props}
    ops=[]
    def place(label,mesh,x,y,z,yaw=0,scale=(1,1,1),**material):
        ops.append(dict(tool='asset',args=dict(op='instantiate',id=mesh,name=label,
            position=pt(x,y,z),rotation=[0,yaw,0],scale=scale,**material)))
    def panel(label,finish,x,y,z,w,h,d):
        place(label,cube,x,y,z,scale=[w,h,d],**PALETTE[finish])
    def module(part,x,z,yaw=0):
        for finish,mesh in parts[part]:
            place(part+' '+finish,mesh,x,0,z,yaw,**PALETTE[finish])
    def flush(label):
        result=batch(label,ops)
        ops.clear()
        return result

    module('portal',0,58)
    module('landing',0,54)
    panel('Airlock crown','basalt',0,4.32,61.7,6.6,.38,6.34)
    for side in (-1,1):
        panel('Blast leaf','zinc',side*2.46,1.88,60,1.6,3.8,.24)
        panel('Sill marker','ochre',side*1.69,1.76,59.85,.1,3.4,.09)
    panel('Landing','zinc',0,-.16,54,9.3,.32,9)
    for side in (-1,1):
        panel('Wing','basalt',side*4.33,.33,54,.43,1,7)
        panel('Coping','ochre',side*4.33,.88,54,.49,.11,7)
        for z in (51,54,56):
            panel('Bollard','basalt',side*3.1,.49,z,.22,.98,.22)
            panel('Beacon','amber',side*3.1,.91,z,.23,.09,.23)
    flush('Portal and approach')
    for z in range(61,92,6):
        module('deck',0,z)
        module('services',0,z)
    flush('Cable and pipe galleries')
    for z in range(64,95,6):
        module('rib',0,z)
    flush('Repeating support frames')
    for x,z,label in ROOMS:
        panel(label+' slab','zinc',x,-.15,z,8.78 if x else 10.85,.30,8.78)
        panel(label+' ceiling','basalt',x,4.22,z,8.71 if x else 10.8,.4,8.64)
        if x:
            panel(label+' sill','basalt',x*.375,-.11,z,2.5,.20,2.91)
            for sign in (-1,1):
                panel(label+' jamb','ochre',x*.31,1.45,z+sign*1.41,.4,2.94,.18)
            panel(label+' lintel','basalt',x*.31,3,z,.5,.31,3.1)
        for dx in (-2.4,0,2.4):
            panel(label+' diffuser','strip',x+dx,3.92,z,.27,.15,4.1)
    for x in (-4.2,-1.4,1.4,4.2):
        module('bulkhead',x,101.26)
    for x in (-5.29,5.29):
        for z in (94.25,97,99.75):
            module('bulkhead',x,z,-90 if x<0 else 90)
    flush('Rooms and instrument panels')
    for x in (-4.2,-1.4,1.4,4.2):
        for finish,mesh in parts['telemetry']:
            place('Telemetry '+finish,mesh,x,2.42,100.96,**PALETTE[finish])
    for dx in (-3.82,-.97,1.38,4.05):
        panel('Service joint','basalt',dx,.009,97.25,.04,.019,7.26)
    for i in range(9):
        panel('Deck joint','basalt',0,.009,93.62+i*.88,10.12,.019,.032)
    for dx in (-1,1):
        panel('Aisle trim','ochre',dx*1.16,.024,95.55,.055,.015,4.94)
    flush('Control readouts and deck markers')

    usage=[]
    def prop(key,x,z,yaw=180):
        row,mesh=objects[key]
        place(row['name'],mesh,x,0,z,yaw,albedo=row['albedo'],roughness=.55,metallic=.18)
        usage.append(key)
    prop('006',-9.85,75.72)
    prop('010',-11.05,72,90)
    prop('018',-7.75,75.56)
    prop('023',-6.21,75.48)
    prop('004',10.96,73.6,-90)
    prop('011',7.9,76.4)
    prop('020',5.49,76.4)
    prop('022',-8,88.36)
    prop('011',-11.23,84.6,90)
    prop('012',8.3,85.7,125)
    prop('020',10.9,87.6,-90)
    prop('015',-2.36,99.9)
    prop('015',.05,99.9)
    prop('017',-2.28,98.57,0)
    prop('017',.06,98.45,-23)
    prop('005',2.46,96.45,154)
    prop('004',4.37,99.26,-90)
    prop('020',-4.48,96.81,90)
    ids=[r['id'] for r in flush('Install equipment')]
    q('select',ids=ids,saveAs='Installed')
    q('transform',selection='Installed',relative=True,position=[0,.012,0])
    q('select',op='clear')
    q('status',op='wait',assets=True)
    bounds=q('query',op='batch',queries=[dict(op='bounds',id=i) for i in ids])['results']
    report['placed']=[dict(asset=key,id=i,**box) for key,i,box in zip(usage,ids,bounds)]
    for i,box in enumerate(bounds):
        if abs(box['min'][1]-Y)>.09:
            raise RuntimeError(f'Check floor support {usage[i]} {box}')
        for other in bounds[:i]:
            if all(min(box['max'][k],other['max'][k])-max(box['min'][k],other['min'][k])>.03 for k in (0,1,2)):
                raise RuntimeError(f'Check equipment overlap {usage[i]} {box} {other}')
    q('view',op='set',quality=0,simplified=False,exposure=-.25,cameraLight=0)
    def light(label,x,y,z,color,intensity,radius):
        ops.append(dict(tool='create',args=dict(op='light',name=label,position=pt(x,y,z),
                          color=color,intensity=intensity,radius=radius)))
    cool=[.65,.85,1]
    warm=[1,.52,.21]
    for z in range(61,95,6):
        light('Gallery wash',0,3.39,z,warm if z==61 else cool,15,6.7)
    for x,z,label in ROOMS:
        light(label+' key',x,3.48,z,cool if x>=0 else warm,22,7.8)
    light('Operations fill',-2.6,2.9,98.42,[.86,.94,1],11,5)
    light('Operations marker',3.3,2.8,98,warm,12,5.6)
    light('Door beacon',0,3.2,56.5,warm,8,4.6)
    flush('Commission lights')
    q('history',op='undo')
    q('history',op='redo')
    q('select',op='clear')
    report['entities']=q('get',op='list',limit=1)['total']
    report['lights']=q('get',op='list',type='light')['total']
    assert report['lights']>=14
    t=time.monotonic()
    q('status',op='wait',terrain=True)
    op=q('scene',op='save')
    report['saved']=q('scene',op='wait',operation=op['operation'])
    report['save_s']=time.monotonic()-t
    assert not report['saved']['dirty']
    print('Saved',report['saved'],flush=True)
    capture(q,output,report)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--instance',required=True)
    parser.add_argument('--name')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--review',action='store_true',help='Inspect an independently opened scene')
    args=parser.parse_args()
    if args.name is None:
        args.name='UndergroundBunker.scene' if args.review else 'BunkerReplay.scene'
    args.output.mkdir(parents=True,exist_ok=True)
    journal=args.output/'requests.jsonl'
    if journal.exists():
        parser.error('Choose an unused output folder for each run')
    report={}
    with Client(args.instance,journal=journal,timeout=300) as c:
        q=c.call
        try:
            report['editor']=q('inspect')
            q('status',op='wait',terrain=True)
            if args.review:
                scene=q('scene')
                assert Path(scene['path']).name==args.name and not scene['dirty'],scene
                report['entities']=q('get',op='list',limit=1)['total']
                report['lights']=q('get',op='list',type='light')['total']
                q('status',op='wait',assets=True)
                check(q,report)
                capture(q,args.output,report)
                # Exercise the same duplicate command as the Outliner and
                # inspect its exact undo/redo behavior without saving the test.
                source=q('get',op='list',name='Autonomous industrial compressor')['items'][0]['id']
                q('select',id=source)
                duplicate=q('asset',op='duplicate',id=source)['id']
                assert q('get',id=duplicate)['asset']==q('get',id=source)['asset']
                q('history',op='undo')
                q('history',op='redo')
                assert q('get',id=duplicate)['asset']==q('get',id=source)['asset']
                q('history',op='undo')
                assert q('get',op='list',limit=1)['total']==report['entities']
                report['outlinerDuplicateRestored']=True
            else:
                build(q,args.name,args.output,report)
        finally:
            (args.output/'report.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    main()

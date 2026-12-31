"""S10 matched material hierarchy replay, under the benchmark lock."""
import csv
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import argparse
import time
from w17_vegetation import HOME, SLOT, read, write, prepare, sky
from w151_metrics import SCOPES,timings

SCOPES.update({'Deferred composition':'composition','Lighting_Pass':'lighting','Material_Residency':'material'})
pose = [-105.47,34.2,14,.5,7]


def sweep(start):
    # Return to the reference pose. All modes follow the same short hill pass.
    for i in range(181):
        t=math.sin(math.pi*i/180)**2
        yield dict(op='teleport',eye=[pose[0]+6*t,pose[1]+13*t,pose[2]-9*t],
                   pitch=pose[3]+.29*t,atFrame=start+i)


def summarize(case,out):
    log=(out/'engine.log').read_text(encoding='utf8',errors='replace')
    if 'Frame limit reached' not in log or re.search(r'\[error\]|\[critical\]|ok=false',log):
        raise RuntimeError(f'Check {out}/engine.log')
    with (out/'materials.csv').open() as f:
        rows=list(csv.DictReader(f))
    data={'case':case,'first_graph':next((int(r['frame']) for r in rows if int(r['graph_active'])),None)}
    if case not in 'AO' and not (data['first_graph'] and data['first_graph']<1000):
        raise RuntimeError(f'Graph not ready {data}')
    if case in 'OV':
        data['images']={name:f'frame-{n}.png' for name,n in re.findall(r'\[ModelCapture\] (\S+) frame (\d+)',log)}
        assert set(data['images'])==({'original'} if case=='O' else {'calibrated','painted','excavated'})
        for path in data['images'].values():
            assert (out/path).is_file()
    else:
        timed=[r for r in rows if 1001<=int(r['frame'])<=1200 and int(r['generated'])]
        def total(key):
            return sum(float(r[key]) for r in timed)
        counts=('generated','geological_pages','surface_pages','geology_skipped','sheet_pages',
                'vista_pages','vista_sheet_pages','surface_evaluations')
        data['counts']={k:int(total(k)) for k in counts}
        assert total('generated')==total('geological_pages')+total('geology_skipped')>0
        data['us']={k:round(total(k),3) for k in ('geology_replay_us','substrate_replay_us','vista_replay_us',
                                                  'camera_bake_us','edit_bake_us','shared_detail_us')}
        data['us']['surface_increment']=(round(total('substrate_replay_us')-total('geology_replay_us'),3)
                                         if total('surface_pages') else 0)
        if not total('vista_pages'):
            data['us']['vista_replay_us']=0
        data['productive_frames']=len(timed)
        data['bytes']={k:int(timed[-1][k]) for k in ('decoded_bytes','height_bytes','surface_bytes','vista_bytes','index_bytes')}
        frames=timings(out)
        flight=[frames[i] for i in range(1300,1480)]
        data['flight_median_ms']={k:round(statistics.median(r[k] for r in flight if k in r),4)
                                  for k in ('cpu','gpu','composition','lighting','material') if any(k in r for r in flight)}
        # The script observes the last retired GPU timestamp pair at frame start.
        composition=[float(r.split()[9]) for r in re.findall(r'\[LightingStats\] (.*)',log)
                     if 1300<=int(r.split()[0])<1480 and float(r.split()[9])>=0]
        assert len(composition)==180
        data['flight_median_ms']['deferred_retired']=round(statistics.median(composition),4)
        edits=[r for r in rows if int(r['frame'])>=1550]
        if case!='A':
            assert any(int(r['visible_refreshed']) for r in edits)
        data['edit']={'invalidated':sum(int(r['invalidated']) for r in edits),
                      'visible_max_frames':max(int(r['visible_latency_frames']) for r in edits),
                      'refresh_frame':next((int(r['frame']) for r in edits if int(r['refreshed'])),None)}
    data['adapter']=re.search(r'\[DX12\] (.+?) vendor=',(out/'console.log').read_text(errors='replace'))[1]
    data['evidence']=out.relative_to(SLOT/'reports').as_posix()
    write(out/'metrics.json',data)
    print(data,flush=True)


def run(case,report):
    out=report/case
    out.mkdir()
    scene,table,tile=prepare('HybridVegetation',out)
    doc=read(scene)
    color=doc['proceduralMaterials']['colors'][0]
    color.update(enabled=case=='O')
    if case=='O':
        color.update(blend=3,chroma=1,luminance=1)
    doc['virtualMaterial']['vegetation']=case!='A'
    write(scene,doc)
    cfg=dict(PROFILE='integrated',PRESET=9,QUALITY=2,EV=0,VSYNC=0,CAMERA_LIGHT=0,ASSET_MAP=table,
             GEO_DIRECT=1,GEO_EVAL=0,VG_ALLOCATOR=2,MESH_MIB=512,FIXED_REPLAY=1,
             GRASS_MODE=3 if case in 'EOV' else 0,GRASS_VOXEL=1,GRASS_REAL=1,GRASS_REFINEMENT=1,
             DISTRIBUTIONS=HOME/'assets/distributions',VEGETATION_TILE=tile,MATERIAL_TRACE=out/'materials.csv',
             SURFACE_EXECUTION={'A':0,'B':0,'C':1}.get(case,7))
    if case not in 'AO':
        cfg.update(COATING=1,SPATIAL_PAIRS=1)
    if case in 'EV':
        cfg['COATING_GRAPH']='assets/materials/SpatialMountain.isograph'
    visual=case in 'OV'
    camera=[-99.4,35.9,14,.56,6] if visual else pose
    args=[]
    actions=[sky(1,14)]
    if visual:
        cfg.update(REVIEW_EXPORT=1,SCRIPT_CAPTURE_ONLY=1)
        args+=['--capture-dir',out]
        width=1440
        def shot(label,frame):
            return dict(op='capture',label=label,atFrame=frame)
        actions += [shot('original' if case=='O' else 'calibrated',1150)]
        frames=1160
        if case=='V':
            actions+=[dict(op='fieldDab',field='Surface / soil',value=[0,.5,1,.5],erase=True,
                           center=[-99.4,32.4,20],radius=2.6,strength=1,falloff=.2,atFrame=1160),
                      dict(op='fieldDab',field='Surface / rock',value=[1,.5,1,.5],
                           center=[-99.4,32.4,20],radius=2.6,strength=1,falloff=.2,atFrame=1180),
                      shot('painted',1280),
                      dict(op='voxel',atFrame=1290,dabs=[dict(tool='subtract',center=[-99.4,31.6,20],
                                                              radius=2.8,strength=1,hardness=1)]),
                      shot('excavated',1420)]
            frames=1430
    else:
        width=960
        cfg.update(BAKE_AUDIT=1,BAKE_AUDIT_END=1200)
        args+=['--profile-dump',out/'profile.csv']
        actions.extend(sweep(1000))
        actions.extend(sweep(1300))
        if case!='A':
            actions.append(dict(op='fieldDab',field='Surface / rock',center=[-105.47,30.5,21],
                                radius=1.25,value=[1,.5,1,.5],strength=1,atFrame=1550))
        frames=1630
    write(out/'actions.json',actions)
    cmd=list(map(str,[HOME/'EditorDx12.exe','--no-splash','--scene',scene,'--headless-size',width,width*9//16,
                      '--headless-camera',*camera[:3],'--headless-pitch',camera[3],'--headless-pivot',camera[4],
                      '--exit-after-frame',frames,'--terrain-script',out/'actions.json',*args]))
    env={k:v for k,v in os.environ.items() if not k.startswith('ISOLITH_')}
    env.update(APPDATA=str(out),LOCALAPPDATA=str(out),TMP=str(out),TEMP=str(out))
    settings={'ISOLITH_'+k:str(v) for k,v in cfg.items()}
    env.update(settings)
    write(out/'run.json',dict(command=cmd,settings=settings))
    print(out,flush=True)
    with (out/'console.log').open('wb') as f:
        run=subprocess.run(cmd,cwd=HOME,env=env,stdout=f,stderr=f,timeout=360)
    shutil.copyfile(HOME/'logs/engine.log',out/'engine.log')
    run.check_returncode()
    summarize(case,out)


def publish(outputs):
    reports=SLOT/'reports'
    cases={}
    captures={}
    for out in outputs:
        data=read(out/'metrics.json')
        case=data['case']
        if case in cases:
            raise ValueError(f'Duplicate case {case}')
        cases[case]=data
        for label,filename in data.get('images',{}).items():
            image=out/filename
            if not image.is_file():
                raise FileNotFoundError(image)
            captures[label]=image.relative_to(reports).as_posix()
    if not cases or len({v['adapter'] for v in cases.values()})!=1:
        raise ValueError('Expected one adapter for all runs')
    if all(case in cases for case in 'ABCDE'):
        if len({cases[c]['counts']['generated'] for c in 'ABCD'})!=1:
            raise ValueError('Unmatched control page counts')
        write(reports/'Hierarchy.json',dict(audit=[1001,1200],flight=[1300,1479],cases=cases))
    if all(case in cases for case in 'OV'):
        html=Path(__file__).with_suffix('.html').read_text(encoding='utf8')
        (reports/'MaterialComparisons.html').write_text(
            html.replace('__CAPTURES__',json.dumps(captures)),encoding='utf8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cases',nargs='?',default='ABCDEOV')
    parser.add_argument('--publish',type=Path,nargs='+',help='Combine completed case directories offline')
    args=parser.parse_args()
    if args.publish:
        publish([p.resolve() for p in args.publish])
        sys.exit()
    if not set(args.cases)<=set('ABCDEOV'):
        parser.error('Choose case letters from ABCDEOV')
    assert read(SLOT.with_suffix('.lease.json'))['state'].lower()=='benchmarking'
    report=SLOT/'reports'/f'hierarchy-{time.time_ns()}'
    report.mkdir()
    for case in args.cases:
        run(case,report)
    publish([report/case for case in args.cases])

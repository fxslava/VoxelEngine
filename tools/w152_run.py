"""Launch from integration under the S07 adapter lock. A case owns fresh preferences and output."""
import csv, hashlib, json, os, re, shutil, subprocess, sys, time
from pathlib import Path
from w152_inputs import digest
from w151_understory import POSES, edits
from w151_run import route
root=Path.cwd()
slot=root.parent
lib=slot/'Wave15Vegetation/library'
demo=slot/'demos'
def write(path,data):
    path.write_text(json.dumps(data,indent=2))
def sky(preset,f=10,bounce=2):
    return dict(op='lighting',environment=dict(preset=preset,bounce=bounce),cameraMode=0,atFrame=f)
def cap(label,f):
    return dict(op='capture',label=label,atFrame=f)
def move(cam,f):
    return dict(op='teleport',eye=cam[:3],pitch=cam[3],atFrame=f)
def private_scene(source,out,home,cfg,name):
    # One small document per launch. All immutable payloads are resolved by
    # the asset map. The editor owns its journal, preferences and later saves.
    doc=json.loads(source.read_text(encoding='utf-8-sig'))
    scene=out/source.name
    recipe=doc['virtualMaterial']
    if recipe.get('field'):
        recipe['field']=str((source.parent/recipe['field']).resolve())
    rows=doc['proceduralMaterials']['distributions']
    doc['proceduralMaterials']['voxelPlacement']=True
    if name.startswith('survey'):
        for r in rows:
            r['weight']*=int(name[6:])*.01
            if 'pilot' not in out.name: r['inheritance']=0.0
    if name=='floorproof':
        for r in rows:
            r.update(slope=[0,52],elevation=[24,100000])
    if name in ('dense','sparse','forest','rocky','mixed'):
        for r in rows:
            if name=='dense' and r['name'] in ('Grass','ShortGrass','Wildflower'): r['weight']=1
            if name=='sparse': r['weight']*=.16
            if name=='mixed' and r['name'] in ('TallGrass','DryGrass','Broadleaf','Fern','Wildflower'):
                r.update(weight=.22,slope=[0,58])
            if name=='forest':
                r.update(weight=dict(Grass=.25,Fern=.38,Broadleaf=.27,Shrub=.065,Rock=.06).get(r['name'],.01),slope=[0,63])
            if name=='rocky' and r['name']=='Rock': r.update(weight=.32,slope=[0,85],scale=[.8,3.2])
    if name in ('meadowReview','combined','high','material','production','day','night'):
        for row in rows: row['inheritance']=0.0
    if name in ('day','night','high','combined','material','production','cave'):
        doc['lighting']['environment']={'preset':4 if name=='night' else 5 if name=='cave' else 1,'bounce':2}
        for key in ('azimuth','elevation','sunIntensity','skyColor','skyIntensity','exposure',
                    'temperature','indirectIntensity','colorOverride','cine','view'):
            doc['lighting'].pop(key,None)
        cfg['CAMERA_LIGHT']=0
    if name in ('meadowReview','combined','high','material','production') or name.startswith('survey'):
        recipe['vegetationNormal']=1.
    variant=out.name.split('-')
    if variant[0] in ('texture','speed','soil'):
        style=({'A':0,'B':8,'C':9,'D':5,'E':6,'F':7,'G':8} if variant[0]=='speed' else
               {'A':0,'B':1,'C':2,'D':3,'E':4,'F':4,'reference':0})
        if variant[:2]==['speed','G']: recipe['clusterVariation']=0.
        recipe.update(vegetationStyle=style[variant[1]],vegetationNormal=.3,
                      soilInfluence=.35 if variant[0]=='soil' else 0)
    if 'auto' in variant or name in ('production','combined','material','high') or (out.parent.name=='manual' and variant[0] in ('flight','angle','solo')):
        recipe.update(vegetationStyle=7,vegetationNormal=.3)
    if recipe.get('vegetationStyle',0)>0:
        side=2048 if variant[:2] in (['texture','F'],['speed','B'],['speed','G']) else 1024
        cfg['VEGETATION_TILE']=slot/f'tiles/meadow-0-{side}.isotile'
        cfg['DISTRIBUTIONS']=slot/'clusters-stats'
    write(scene,doc)
    write(scene.with_suffix('.w6.json'),recipe)
    bindings=[]
    for line in (home/'assets.tsv').read_text(encoding='utf-8-sig').splitlines():
        key,value=line.split('\t')
        bindings.append(str(home/key)+'\t'+value)
    for file in source.with_suffix('.layers').rglob('*'):
        if file.is_file(): bindings.append(str(out/file.relative_to(source.parent))+'\t'+str(file))
    table=out/'assets.tsv'
    table.write_text('\n'.join(bindings)+'\n')
    cfg['ASSET_MAP']=table
    cfg.pop('MEADOW',None)
    return scene

def run(case,manual=False,*,reference=slot,configure=None):
    parts=case.split('-')
    name=parts[0]
    control='base' in parts
    tree=slot/'workers/control' if control else root
    home=tree/'out/dev/src/editor'
    exe=home/'EditorDx12.exe'
    revision=subprocess.check_output(['git','-C',tree,'rev-parse','HEAD'],text=True).strip()
    if revision!=json.loads((home/'inputs.json').read_text())['commit']: raise ValueError('Rebind assets')
    out=slot/('manual' if manual else 'reports')/(case+'-'+str(time.time_ns()) if manual else case)
    out.mkdir(parents=True)
    shared=manual and configure is not None
    prefs=(slot/'manual' if shared else out)/'prefs'
    prefs.mkdir(parents=True,exist_ok=shared)
    env={k:v for k,v in os.environ.items() if not k.startswith('ISOLITH_')}
    env.update(APPDATA=str(prefs),LOCALAPPDATA=str(prefs),TEMP=str(out),TMP=str(out))
    scene='assets/scenes/Mountain.scene'
    camera=[-105.47,32.24,17,.22,3]
    cfg=dict(DRED=1,ASSET_MAP=home/'assets.tsv',PROFILE='integrated',CAMERA_LIGHT=1,PRESET=9,QUALITY=2,
        EV=0,VSYNC=0,GEO_EVAL=int('simple' in parts),GEO_DIRECT=1,GRASS_MODE=3,GRASS_VOXEL=1,GRASS_REAL=1,
        VG_ALLOCATOR=2,MESH_MIB=512,DISTRIBUTIONS=lib if control or 'original' in parts else slot/'clusters',MEADOW=1)
    shots='visual' in parts
    frames=130
    args=[]
    actions=[]
    if not manual:
        cfg.update(FIXED_REPLAY=1,GRASS_PROFILE=1,GRASS_TRACE=out/'grass.csv',
                   MATERIAL_TRACE=out/'materials.csv',RESOURCE_TRACE=out/'resources.csv')
    if 'ldr' in parts: cfg['GRASS_HDR']=0
    if 'none' in parts: cfg.update(GRASS_MODE=0,GRASS_VOXEL=0)
    if name in ('individual','clusters'):
        cfg.update(BAKE_FOOTPRINTS=lib,FOOTPRINT_CLUSTER=int(name=='clusters'),DISTRIBUTIONS=slot/(case if 'stats' in parts else name))
        frames=8
    if name in ('paint','layers','seed'):
        if 'material' in parts: cfg.update(GEO_VEGETATION=1)
        if not manual and name!='seed':
            cfg.update(TRACE_INPUT=1,VEGETATION_INPUT=1,SECTION_INPUT_TRACE=out/'input.csv')
            if name=='layers': cfg.update(LAYER_INPUT=1)
        frames=225 if name!='seed' else 80
        if not shots and not manual and (name=='seed' or 'save' in parts): args+=['--save-after',frames-8,'--save-scene',out/'Meadow.scene']
    if name in ('build','reload'):
        scene=slot/'reports'/('seed' if name=='build' else 'layers')/'Meadow.scene'
        if name=='build':
            demo.mkdir(exist_ok=True)
            actions=edits(slot/'Wave15Vegetation/Rock/lod0.obj')
            args+=['--save-after',99,'--save-scene',demo/'Understory.scene']
    if name in ('mountain','compare','flight','lighting','material','combined','geometry','solo','angle','high','inspect','handles','caves','day','night'):
        if name=='caves': scene='assets/scenes/MountainCaves.scene'
        if name=='inspect': cfg['INSPECT_ASSET']='dist://FloweringGrass'
        if name=='handles':
            camera[1]=45
            cfg['PARAMETER_PLAYGROUND']=1 if manual else 2
            frames=390
        if name=='compare':
            actions=route(shots)
        if name=='lighting':
            frames=385
            for i,label in enumerate(('clear','sunset','twilight','night','bounceOff','bounceOn')):
                f=16+60*i
                actions.append(sky([1,2,3,4,1,1][i],f,0 if i==4 else 2))
                if shots: actions.append(cap(label,f+54))
        if name in ('day','night','combined','material','solo','flight','angle','high'):
            actions=[sky(4 if name=='night' else 1)]
        if name in ('combined','material','solo','flight','angle','high'):
            cfg.update(GEO_VEGETATION=1)
        if name=='solo': cfg.update(GRASS_MODE=0,GEO_VEG_NEAR=0,GEO_VEG_FAR=1,GEO_VEG_LOD=0)
        if name=='high': camera=[-105,174,10,1.44,150]
        if name in ('geometry','flight','solo','angle'):
            frames=260
            for f in range(50,236):
                t=(f-50)/185
                if f in (50,75,100,125,150,175,200,225,235):
                    if shots: actions.append(cap('alt'+str(f),f))
                    continue
                actions.append(move([-105.47,32.24+135*t*t,17-42*t,.22+t*(.35 if name=='angle' else 1.25)],f))
    if name in ('tour','inside','stacked','lower','ceiling','wall','upper','sculpt','roof'):
        scene=reference/'demos/Understory.scene'
        camera=POSES.get(name,POSES['lower'])
        if name=='ceiling' and (demo/'calcite').exists(): cfg['DISTRIBUTIONS']=demo/'calcite'
        if name=='tour':
            frames=445
            for i,key in enumerate(('meadow','stacked','upper','lower','wall','ceiling','solid')):
                actions+=[move(POSES[key],16+60*i),cap(key,70+60*i)]
        elif name=='inside':
            frames=310
            for i,key in enumerate(('off','on','night','cave')):
                actions+=[sky([1,1,4,5][i],10+i*74,0 if not i else 2),cap(key,78+i*74)]
    if name in ('mips','vista','return','long','oblique','grazing','hills','extended','coverflight','colorflight','angles'):
        cfg.update(GEO_VEGETATION=1,GRASS_MODE=0 if name in ('mips','vista','coverflight','colorflight') else 3)
        if name in ('mips','vista','coverflight','colorflight'):
            cfg.update(GEO_EVAL=1,GEO_VEG_NEAR=0,GEO_VEG_FAR=1,GEO_VEG_LOD=0)
        if name=='extended':
            cfg.update(GEO_VEGETATION=0,GRASS_DISTANCE=160,GRASS_MAX_PATCHES=1048576,
                       GRASS_LOD0=14,GRASS_LOD1=32,GRASS_THIN_START=110,
                       GRASS_POOL_MIB0=576,GRASS_POOL_MIB1=224,GRASS_POOL_MIB2=90)
        if 'bare' in parts: cfg.update(GEO_VEGETATION=0,GRASS_MODE=0)
        if 'billboards' in parts: cfg['GEO_VEGETATION']=0
        if 'unboosted' in parts: cfg.update(GEO_VEG_BOOST=1,GEO_VEG_GRAZING=0)
        if 'p7a' in parts: cfg['GEO_GENERATOR']='P7a'
        if name=='mips':
            # Stand still on the meadow. Coarse parents are present when the
            # next finer request arrives. Verify actual lookup provenance too.
            camera=[-105.47,32.24,17,1.15,3]
            f=12
            for level in range(12,-1,-1):
                actions.append(dict(op='geology',atFrame=f,refinement=5,forceLevel=level,coverageProbe=9))
                if level in (6,3,1,0): actions.append(cap('parent'+str(level),f+2))
                f+=70 if level>=3 else (160 if level else 400)
                actions+=[cap('level'+str(level),f),
                          dict(op='geology',atFrame=f+1,coverageProbe=10),cap('rgb'+str(level),f+6),
                          dict(op='geology',atFrame=f+7,coverageProbe=3),cap('albedo'+str(level),f+12)]
                f+=15
            frames=f+10
        elif name in ('vista','hills','grazing','angles'):
            frames=325
            for i,(label,cam) in enumerate([('grazing',[-105,33,16,.045]),('ridge',[-105,90,-125,.22]),
                                            ('horizon',[-105,195,-320,.19]),('vista',[60,380,-710,.36])]):
                actions+=[move(cam,10+78*i),cap(label,82+78*i)]
                if name=='vista':
                    actions.append(dict(op='geology',atFrame=12+78*i,coverageProbe=9))
                    actions+=[dict(op='geology',atFrame=83+78*i,coverageProbe=10),cap('rgb'+label,86+78*i)]
            actions.sort(key=lambda a:a['atFrame'])
        else:
            frames=412
            if name in ('coverflight','colorflight'):
                cfg.update(GEO_VEG_NEAR=24,GEO_VEG_FAR=55)
                actions.append(dict(op='geology',atFrame=12,coverageProbe=9 if name=='coverflight' else 10))
            for f in range(48,389):
                t=1-abs(f-218)/170
                if (f-48)%17==0:
                    if shots: actions.append(cap('flight'+str(f),f))
                    continue
                actions.append(move([-105.47+8*t,32.24+190*t*t,17-52*t,.22+t*(.29 if name=='oblique' else 1.25)],f))
    if name=='survey':
        scene=private_scene(reference/'reports/seed/Meadow.scene',out,home,cfg,'survey'+parts[1])
        cfg.update(GEO_VEGETATION=1,CAMERA_LIGHT=0,REVIEW_FOV=57)
        if 'single' in parts: cfg['DISTRIBUTIONS']=slot/'individual'
        if 'early' in parts: cfg.update(GEO_VEG_NEAR=18,GEO_VEG_FAR=48)
        if 'gain' in parts: cfg.update(GEO_VEG_BOOST=1.7,GEO_VEG_GRAZING=.8)
        if 'only' in parts: cfg.update(GRASS_MODE=0,GEO_VEG_NEAR=0,GEO_VEG_FAR=1)
        camera=[-105.47,42,20,1.56,11]
        actions=[sky(1)]
        for i,(label,y) in enumerate([('near',42),('mid',68),('far',116),('vista',217)]):
            f=14+i*124
            actions+=[move([-105.47,y,20,1.56],f),cap('lit'+label,f+72)]
            for j,(channel,view) in enumerate([('world',11),('coverage',12),('albedo',13),('linear',14)]):
                actions+=[dict(op='geology',atFrame=f+73+11*j,coverageProbe=view),cap(channel+label,f+82+11*j)]
            actions.append(dict(op='geology',atFrame=f+117,coverageProbe=0))
        frames=f+122
    if name in ('texture','speed','soil'):
        import math
        scene=private_scene(reference/'reports/seed/Meadow.scene',out,home,cfg,'meadowReview')
        cfg.update(GEO_VEGETATION=int(case.split('-')[:2]!=['speed','A']),CAMERA_LIGHT=0,REVIEW_FOV=57,
                   GEO_VEG_NEAR=0,GEO_VEG_FAR=1,GEO_VEG_LOD=0,GRASS_MODE=0,
                   GEO_VEG_STRENGTH=.56,GEO_VEG_BOOST=1.14,GEO_VEG_BOOST_START=3,GEO_VEG_BOOST_END=7,
                   GEO_VEG_GRAZING=4,DISTRIBUTIONS=slot/'clusters-stats',REVIEW_LONG_TRACE=1)
        if parts[1]=='reference':
            cfg.update(GRASS_MODE=3,GEO_VEG_STRENGTH=0,GRASS_DISTANCE=320,GRASS_MAX_PATCHES=1048576,
                       GRASS_LOD0=14,GRASS_LOD1=32,GRASS_THIN_START=270,
                       GRASS_POOL_MIB0=576,GRASS_POOL_MIB1=224,GRASS_POOL_MIB2=160)
            if 'expanded' in parts:
                # The normal ten-page discovery radius ends at 156.25 m.
                # Use larger resource limits only for the geometric reference.
                cfg.update(GRASS_SCAN_PAGES=22,GRASS_SURFACE_PAGES=2048,
                           GRASS_PAGES_PER_FRAME=64,GRASS_CUBES_PER_FRAME=1024)
        def pose(d,angle,shift=0):
            return [-105.47+shift,31+d*math.sin(angle),20-d*math.cos(angle),angle]
        def probe(f,v,**kw):
            return dict(op='geology',atFrame=f,coverageProbe=v,**kw)
        camera=pose(34,1.56)+[34]
        actions=[sky(1,12)]
        if name=='speed':
            camera=[-105.47,32.24,17,1.15,3]
            for level in range(12,-1,-1):
                f=24+(12-level)*78
                actions.append(probe(f,0,refinement=5,forceLevel=level))
                if 'load' in parts:
                    # Hold projected page size roughly constant. Vary the
                    # observed region between bursts to charge real misses.
                    distance=min(960.,.56*2**level)
                    for j,offset in enumerate((0.,.76,-.76)):
                        actions.append(move(pose(distance+1.,1.56,offset*min(620.,distance)),f+1+25*j))
                if shots:
                    actions.append(cap('lit'+str(level),f+55))
                    if parts[1]!='A':
                        actions.extend([probe(f+56,3),cap('albedo'+str(level),f+69),
                                        probe(f+70,9),cap('level'+str(level),f+74),probe(f+75,0)])
            frames=1055
        elif shots:
            f=16
            for scale,d in (('',34),('Far',90),('Horizon',250)):
                for label,a in (('over',1.56),('oblique',.65),('grazing',.16)):
                    k=label+scale
                    actions.extend([move(pose(d,a),f),probe(f+1,0),cap('lit'+k,f+55),
                                    probe(f+56,13),cap('albedo'+k,f+66),probe(f+67,12),cap('mask'+k,f+77)])
                    f+=82
            actions.append(probe(f,0))
            f+=1
            for i,shift in enumerate([0,.32,.64,.32,0]):
                actions+=[move(pose(90,.65,shift),f),cap('motion'+str(i),f+18)]
                if i in (0,4): actions.append(cap('hold'+str(i),f+34))
                f+=36
            frames=f+10
        else:
            for frame in range(16,321):
                t=.5-.5*math.cos(2*math.pi*(frame-16)/304)
                actions.append(move(pose(34+216*t,1.56-1.4*t),frame))
            frames=340
    if name in ('raking','vertical'):
        # Same terrain and area as the overhead survey. Keep all six stack
        # edits and the oblique route in one editor process.
        import math
        scene=private_scene(reference/'reports/seed/Meadow.scene',out,home,cfg,'meadowReview')
        rows=json.loads(scene.read_text())['proceduralMaterials']['distributions']
        cfg.update(GEO_VEGETATION=1,CAMERA_LIGHT=0,REVIEW_FOV=57)
        def at(d):
            if name=='vertical': return [-105.47,31+d,20,1.56]
            return [-105.47,31+d*math.sin(.38),20-d*math.cos(.38),.38]
        camera=at(13)+[13]
        actions=[sky(1)]
        f=16
        for density in (100,75,50,25,10,0):
            if density!=100:
                for r in rows:
                    actions.append(dict(op='distribution',name=r['name'],density=r['weight']*density*.01,atFrame=f))
                    f+=1
            for label,d in zip(('near','mid','far','vista'),(11,37,85,186) if name=='vertical' else (13,37,85,186)):
                suffix=label+'x'+str(density)
                actions+=[move(at(d),f),cap('lit'+suffix,f+58)]
                for j,(channel,view) in enumerate([('world',11),('coverage',12),('albedo',13),('linear',14)]):
                    actions+=[dict(op='geology',atFrame=f+59+10*j,coverageProbe=view),cap(channel+suffix,f+67+10*j)]
                actions.append(dict(op='geology',atFrame=f+98,coverageProbe=0))
                f+=101
        frames=f+10
    if name=='film':
        import math
        frames=560
        cfg.update(GEO_VEGETATION=1,REVIEW_FOV=62)
        actions=[sky(1)]
        for i in range(241):
            t=math.sin(math.pi*i/240)**2
            f=52+2*i
            pose=[-105.47+9*t,32.24+190*t*t,17-92*t,.22+1.18*math.sin(math.pi*t)**2+.045*t]
            actions+=[move(pose,f),cap('step'+str(i),f+1)]
    if name=='horizon':
        camera=[-105.47,38,17,-.24,12]
        frames=315
        for i,key in enumerate(('day','sunset','twilight','stars')):
            actions+=[sky(i+1,12+i*75),cap(key,76+i*75)]
    if name=='compare' and ('enhanced' in parts or 'auto' in parts):
        cfg['GEO_VEGETATION']=1
    if name=='compare' and 'lit' in parts:
        actions.insert(0,sky(1,10,0 if 'direct' in parts else 2))
    if name=='diagnostics':
        cfg.update(GEO_VEGETATION=1,GEO_VEG_VIEW=int(parts[1]),GEO_VEG_NEAR=0,GEO_VEG_FAR=1,GEO_VEG_LOD=0)
        camera=[-105,74,6,.88,55]
    if name in ('dense','sparse','mixed','rocky','forest','cave','entrance','author','production'):
        scene=(reference/'reports/seed/Meadow.scene' if name=='production' and configure
               else reference/'demos/Understory.scene')
        camera=POSES.get(dict(cave='lower',entrance='stacked',rocky='solid').get(name,'meadow'))
        if name=='author': scene=slot/'reports/layers-save/Meadow.scene'
        cfg.update(GEO_VEGETATION=1)
    # Meadow calibration uses distribution weights and original linear pigment.
    # Keep the isolated forced-level and explicit variant experiments independent.
    calibrated=name in ('vertical','raking','return','extended','oblique','hills','vista','film','coverflight','colorflight',
                        'flight','angle','combined','material','high','solo','production','grazing','long') or (
                        name=='survey' and 'final' in parts)
    if calibrated and 'unboosted' not in parts:
        cfg.update(GEO_VEG_STRENGTH=.56,GEO_VEG_BOOST=1.14,GEO_VEG_BOOST_START=3,GEO_VEG_BOOST_END=7,
                   GEO_VEG_GRAZING=4)
        if name not in ('solo','vista'): cfg.update(GEO_VEG_NEAR=20,GEO_VEG_FAR=51)
    if 'fallback' in parts: cfg['GRASS_HDR']=0
    if 'wide' in parts: cfg['REVIEW_FOV']=72
    if 'narrow' in parts: cfg['REVIEW_FOV']=30
    if name in ('flight','angle','geometry','solo') and 'mask' in parts:
        cfg.update(GEO_VEGETATION=1,GEO_VEG_VIEW=1,GRASS_MODE=0)
    if name in ('flight','angle','geometry','solo') and 'albedo' in parts:
        cfg.update(GEO_VEGETATION=1,GEO_VEG_VIEW=3,GRASS_MODE=0)
    if 'unlit' in parts: cfg['GRASS_MODE']=1
    if name=='views':
        scene=private_scene(reference/'reports/seed/Meadow.scene',out,home,cfg,'meadowReview')
        cfg.update(GEO_VEGETATION=1,GEO_EVAL=1,GEO_VEG_NEAR=0,GEO_VEG_FAR=1,GRASS_MODE=0)
        camera=[-105.47,43,20,1.13,10]
        for i,label in enumerate(('coverage','geology','composite','transition','eligibility','level','density','alpha')):
            f=60+i*18
            actions+=[dict(op='geology',atFrame=f,coverageProbe=i+1),cap(label,f+12)]
        frames=214
    if name=='signed':
        scene=private_scene(demo/'Understory.scene',out,home,cfg,'signed')
        cfg.update(GEO_VEGETATION=1,GEO_VEG_NEAR=0,GEO_VEG_FAR=1,GRASS_MODE=0,GEO_EVAL=1)
        camera=POSES['lower']
        for i,label in enumerate(('lower','wall','ceiling')):
            f=14+i*80
            actions+=[move(POSES[label],f),dict(op='geology',atFrame=f+1,coverageProbe=1),cap(label,f+60),
                      dict(op='geology',atFrame=f+62,coverageProbe=5),cap('gate'+label,f+73)]
        frames=265
    if name=='backlit':
        actions=[dict(sky(1,14),azimuth=90,elevation=14)]
        if 'off' in parts:cfg['GRASS_TRANSMISSION']=0
    if name=='spline':
        camera=[92,185,-344,0,40]
        args+=['--exercise-spline-gizmos']
        frames=592
    if name=='blades':
        cfg.update(GRASS_MODE=2)
    if name=='lod':
        cfg.update(GRASS_MODE=4)
    if name=='shading':
        frames=348
        for i,(label,view) in enumerate([('albedo',1),('direct',3),('shadow',4),('indirect',6),('lit',0)]):
            actions+=[dict(sky(1,10+i*66),view=view),cap(label,68+i*66)]
    if name in ('wall','ceiling','lower') and 'coverage' in parts:
        cfg.update(GEO_VEGETATION=1,GEO_VEG_NEAR=0,GEO_VEG_FAR=1,GEO_VEG_VIEW=1,GRASS_MODE=0)
    if name=='floorproof':
        scene=private_scene(demo/'Understory.scene',out,home,cfg,'floorproof')
        camera=POSES['ceiling']
        actions=[sky(5),cap('ceiling',122),move(POSES['roof'],133),cap('roof',210)]
        frames=218
        if 'off' in parts: cfg['GRASS_MODE']=0

    if name=='handles' and 'save' in parts: args+=['--save-after',381,'--save-scene',out/'Handles.scene']
    if name=='reopen': scene=slot/'reports/handles-save/Handles.scene'
    if name=='reload' and 'save' in parts: scene=slot/'reports/layers-save/Meadow.scene'
    if name=='inspect' and configure:
        scene=private_scene(reference/'reports/seed/Meadow.scene',out,home,cfg,'production')
    if name in ('lower','wall','ceiling','tour','inside','cave','entrance','stacked','upper','roof','sculpt','production','dense','sparse','mixed','forest','rocky','author','reload','reopen','compare'):
        if name=='compare': scene=reference/'reports/seed/Meadow.scene'
        scene=private_scene(scene,out,home,cfg,name)
    if name in ('mips','return','extended','oblique','hills','vista','film','coverflight','colorflight',
                'flight','angle','geometry','solo','lighting','shading','horizon','diagnostics','grazing','long'):
        scene=private_scene(reference/'reports/seed/Meadow.scene',out,home,cfg,'meadowReview')
    if name=='shading' and 'cave' in parts:
        camera=POSES['lower']
        scene=private_scene(demo/'Understory.scene',out,home,cfg,'cave')
    if name in ('return','extended','oblique','hills','grazing','long','geometry'):
        actions.insert(0,sky(1))
    if manual and name not in ('flight','angle','return','hills','film'):
        if name in ('day','night','high','combined','material'):
            scene=private_scene(reference/'reports/seed/Meadow.scene',out,home,cfg,name)
        actions=[sky(4 if name=='night' else 5 if name=='cave' else 1,14)] if name in ('day','night','cave','production','material','combined','high','geometry','solo') else []
    if manual and not control:
        cfg.setdefault('VEGETATION_TILE',slot/'tiles/meadow-0-1024.isotile')
        if cfg['DISTRIBUTIONS']==slot/'clusters' and (slot/'clusters-stats').is_dir():
            cfg['DISTRIBUTIONS']=slot/'clusters-stats'
        actions=[a for a in actions if a['op']!='capture']
    if configure:
        scene,camera,frames,actions=configure(case,manual,out,cfg,camera,frames,actions,scene,args)
    if actions:
        write(out/'actions.json',actions)
        args+=['--terrain-script',out/'actions.json']
    if manual or name in ('paint','layers','inspect','handles'):
        args+=['--initial-camera',*camera]
    else:
        args+=['--headless-size',*((2560,1440) if '1440' in parts else (1920,1080)),
               '--headless-camera',*camera[:3],'--headless-pitch',camera[3],'--headless-pivot',camera[4]]
    if not manual: args+=['--exit-after-frame',frames,'--profile-dump',out/'profile.csv']
    if shots:
        args+=['--capture-dir',out]
        if not control and name not in ('layers','handles','paint','spline','inspect'):
            cfg['REVIEW_EXPORT']=1
    cmd=list(map(str,[exe,'--no-splash','--scene',scene,*args]))
    env.update({'ISOLITH_'+k:str(v) for k,v in cfg.items()})
    receipt=dict(commit=revision,command=cmd,settings={k:v for k,v in env.items() if k.startswith('ISOLITH_')},
                 exe=digest(exe),map=digest(home/'assets.tsv'),start=time.time())
    if Path(scene).is_absolute(): receipt['scene']=digest(Path(scene))
    write(out/'run.json',receipt)
    print(case,flush=True)
    with (out/'console.log').open('wb') as log:
        result=subprocess.run(cmd,cwd=home,env=env,stdout=log,stderr=log,timeout=None if manual else 420)
    for n in ('engine.log','dx12-session.log','dx12-errors.log'):
        src=home/'logs'/n
        if src.is_file(): shutil.copyfile(src,out/n)
    receipt.update(exit=result.returncode,elapsed=time.time()-receipt['start'])
    write(out/'run.json',receipt)
    trace=(out/'engine.log').read_text(encoding='utf-8-sig',errors='replace')
    if result.returncode or (not manual and 'Frame limit reached' not in trace) or re.search(r'\[error\]|\[critical\]|ok=false',trace):
        raise RuntimeError(f'{case} exit={result.returncode}, inspect {out}')
    print('passed',round(receipt['elapsed'],1),'s',flush=True)
if __name__=='__main__':
    for case in sys.argv[1:]: run(case)

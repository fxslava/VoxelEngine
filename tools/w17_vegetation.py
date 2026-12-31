"""Editable Mountain demonstrations. Only the small scene documents are authored here."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
SLOT = ROOT.parent
HOME = ROOT/'out/dev/src/editor'
DEMOS = ('Grass', 'MixedVegetation', 'HybridVegetation', 'MountainCaves', 'VistaFlight')


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write(path, data):
    path.write_text(json.dumps(data, indent=2)+'\n', encoding='utf8')


def install(runtime):
    if runtime != HOME or not SLOT.with_suffix('.lease.json').is_file():
        return
    shell = shutil.which('pwsh') or 'pwsh'
    if (ROOT/'out/control/src/editor/EditorDx12.exe').is_file():
        (SLOT/'LaunchWave17Control.cmd').write_text(
            f'@echo off\n"{shell}" -NoProfile -File '
            '"%~dp0integration\\tools\\w17_launch.ps1" -Demo HybridMountain -Control %*\n'
            'if errorlevel 1 exit /b 1\n', encoding='utf8')
    choices = list(DEMOS)
    if (SLOT/'calibration/palette.json').is_file():
        from w17_spatial import install as spatial
        spatial(SLOT/'calibration',runtime)
        choices.append('CalibratedMountain')
        if (SLOT/'full/FullMountain.bin').is_file() and (SLOT/'full/FullFamilies.png').is_file():
            from w17_spatial import install_full
            install_full(SLOT/'full',runtime)
            choices.append('FullMountain')
    (SLOT/'LaunchMountain.cmd').write_text(
        f'@echo off\n"{shell}" -NoProfile -File '
        '"%~dp0integration\\tools\\w17_launch.ps1" -Demo Mountain %*\n'
        'if errorlevel 1 exit /b 1\n', encoding='utf8')
    for demo in choices:
        prepare(demo, SLOT/'vegetation'/demo)
        path = SLOT/f'Launch{demo}.cmd'
        path.write_text(f'@echo off\n"{shell}" -NoProfile -File '
                        f'"%~dp0integration\\tools\\w17_vegetation.ps1" -Demo {demo} %*\n'
                        'if errorlevel 1 (\n  if "%~1"=="" pause\n  exit /b 1\n)\n', encoding='utf8')


def mixed(rows):
    # S07 Understory + the MixedClusters overrides. Preserve the layer IDs,
    # color bindings, direct density stroke and the 15.3 exterior restriction.
    rules = {
        'Grass': dict(weight=.74, slope=[0,52], surfaceAlignment=.86),
        'Wildflower': dict(elevation=[24,100000]),
        'ShortGrass': dict(weight=.48, slope=[0,55], surfaceAlignment=1),
        'Broadleaf': dict(scale=[.85,1.3], surfaceAlignment=1),
        'FloweringGrass': dict(elevation=[10,20], weight=.15),
        'Fern': dict(scale=[.85,1.45], surfaceAlignment=1),
        'Shrub': dict(elevation=[24,100000], weight=.018),
        'Rock': dict(scale=[1.25,3.4], slope=[126,180], surfaceAlignment=1, weight=.14),
    }
    for row in rows:
        row.update(rules.get(row['name'], {}), inheritance=1.)
        if row['name'] in ('TallGrass','DryGrass','Broadleaf','Fern','Wildflower'):
            row.update(weight=.22, slope=[0,58])


def document(demo, assets):
    doc = read(assets['assets/scenes/Mountain.scene'])
    snap = doc['voxelSnapshot']
    rows = doc['proceduralMaterials']['distributions']
    if demo == 'MountainCaves':
        caves = read(assets['assets/scenes/MountainCaves.scene'])
        # Retain the actual caves terrain, external VVM and VVC. Share only
        # the field library required by the Meadow rules and geology.
        caves['voxelSnapshot']['files']['fields.vvf'] = snap['files']['fields.vvf']
        for key in ('proceduralMaterials','volumetricFields','virtualMaterial'):
            caves[key] = doc[key]
        doc = caves
    if demo not in ('HybridVegetation','CalibratedMountain','FullMountain'):
        doc['lighting'] = read(Path(__file__).with_name('w17_meadow_lighting.json'))
    if demo == 'Grass':
        rows[:] = [r for r in rows if r['uri']=='builtin://Grass']
        rows[0]['inheritance'] = 1.
        doc['virtualMaterial']['vegetation'] = False  # Original blades-only launch
    elif demo in ('MixedVegetation','HybridVegetation','CalibratedMountain','FullMountain'):
        mixed(rows)
        if demo in ('HybridVegetation','CalibratedMountain','FullMountain'):
            # Dense grass under the mixed population, with outdoor rocks.
            for row in rows:
                if row['name']=='Grass':
                    row.update(weight=1., slope=[0,90])
                if row['name'] in ('Rock','FloweringGrass'):
                    row.update(weight=.015 if row['name']=='Rock' else .035,
                               slope=[0,60], elevation=[-100000,100000], scale=[.82,1.18])
            doc['proceduralMaterials']['colors'][0]['enabled'] = demo=='HybridVegetation'
            doc['virtualMaterial']['texelsPerPixel'] = 1.
    return doc


def prepare(demo, out):
    out.mkdir(exist_ok=True, parents=True)
    inputs = read(HOME/'inputs.json')['assets']
    assets = {k:Path(v['source']) for k,v in inputs.items()}
    doc = document(demo, assets)
    scene = out/(doc['name']+'.scene')
    # Keep manual saves and their new snapshot generations private.
    if not scene.exists():
        write(scene, doc)
    paths = {HOME/k:v for k,v in assets.items()}
    for k,v in assets.items():
        if k.startswith('assets/scenes/'):
            paths[out/Path(k).relative_to('assets/scenes')] = v
    if demo=='MountainCaves':
        layer = scene.with_suffix('.layers')/doc['voxelSnapshot']['id']
        fields = next(v for k,v in assets.items() if k.startswith('assets/scenes/Mountain.layers/') and k.endswith('/fields.vvf'))
        paths[layer/'fields.vvf'] = fields
    table = out/'assets.tsv'
    table.write_text(''.join(f'{k}\t{v}\n' for k,v in paths.items()), encoding='utf8')
    return scene, table, assets['assets/distributions/meadow-0-1024.isotile']


def sky(preset, frame):
    return dict(op='lighting',environment=dict(preset=preset,bounce=2),cameraMode=0,atFrame=frame)


def flight():
    # Reconstruct the 15.3 film-auto route without importing old slot paths.
    actions = [sky(1,10)]
    for i in range(241):
        t = math.sin(math.pi*i/240)**2
        actions.append(dict(op='teleport', eye=[-105.47+9*t,32.24+190*t*t,17-92*t],
                            pitch=.22+1.18*math.sin(math.pi*t)**2+.045*t, atFrame=52+2*i))
    return actions+[dict(sky(1,590),azimuth=225,elevation=17,exposure=.65),
                    dict(sky(2,820),azimuth=112,elevation=9,cine=dict(flare=True))]


# Leave time for asynchronous DXC and driver PSO creation on a cold cache.
WARMUP = 500


def edit_smoke():
    spot = dict(field='Meadow / density',center=[-105.5,30.5,20])
    def probe(f,v):
        return dict(spot,op='fieldProbe',atFrame=f,expected=v)
    def dab(f,erase):
        return dict(spot,op='fieldDab',atFrame=f,radius=1.25,falloff=0,strength=1,
                    value=[1,0,0,0],erase=erase)
    actions = [dict(op='capture',atFrame=235,label='combined'),probe(240,0),dab(245,False),
            probe(255,1),dab(270,True),probe(280,0),dict(op='fieldUndo',atFrame=285),
            probe(290,1),dict(op='fieldRedo',atFrame=295),probe(300,0),
            dict(op='voxel',atFrame=310,dabs=[dict(tool='subtract',center=[-105.47,29.8,21],
                                                   radius=2.8,strength=1,hardness=1)]),
            dict(op='undo',atFrame=370),dict(op='redo',atFrame=407)]
    return [dict(a,atFrame=a['atFrame']+WARMUP) for a in actions]


def verify(demo,out):
    log = (out/'engine.log').read_text(encoding='utf8', errors='replace')
    if 'Frame limit reached' not in log or re.search(r'\[error\]|\[critical\]|ok=false',log):
        raise RuntimeError(f'Check {out}/engine.log')
    with (out/'grass.csv').open() as f:
        grass = list(csv.DictReader(f))
    def peak(name):
        return max(int(r[name]) for r in grass)
    result = {k:peak(k) for k in ('draw0','mesh0','billboards','meshLayers','s24','coatedRoots')}
    if not result['draw0'] or (demo!='Grass' and not result['mesh0']):
        raise RuntimeError(f'Missing vegetation draws {result}')
    if demo in ('HybridVegetation','CalibratedMountain','FullMountain'):
        for pattern in (r'\[VegetationMaterial\].*11 layers.*mode=2',r'\[Surface\].*mask words',
                        r'\[Graph\] ready',r'\[ModelCapture\] combined'):
            if not re.search(pattern,log):
                raise RuntimeError(pattern)
        if len(re.findall(r'\[FieldProbe\] Meadow / density',log))!=5:
            raise RuntimeError('Missing vegetation paint or erase probes')
        for op in ('voxel','undo','redo'):
            if not re.search(r'\[TerrainScript\] \d+ '+op+r' ok=true',log):
                raise RuntimeError(op)
        with (out/'materials.csv').open() as f:
            pages = list(csv.DictReader(f))
        if not any(int(r['graph_active']) and int(r['frame'])==WARMUP+235 for r in pages):
            raise RuntimeError('Graph not active before capture')
        result['invalidated'] = sum(int(r['invalidated']) for r in pages if int(r['frame'])>=245+WARMUP)
        result['retired'] = sum(int(r['retired']) for r in grass if int(r['frame'])>=310+WARMUP)
        result['anchors'] = [int(next(r['anchorXor'] for r in grass if int(r['frame'])>=f+WARMUP))
                             for f in (305,362,401,447)]
        def alternating(values):
            return values[:2]==values[2:] and values[0]!=values[1]
        result['meshRules'] = [int(next(r['meshRuleSum'] for r in grass if int(r['frame'])>=f+WARMUP))
                               for f in (234,268,282,290)]
        if not alternating(result['meshRules']) or not alternating(result['anchors']):
            raise RuntimeError(f'Vegetation invalidation failed {result}')
        if not any(int(r['coatedRoots']) for r in grass if int(r['frame'])<WARMUP+235) or not result['invalidated']:
            raise RuntimeError(f'Check tint refinement and invalidation {result}')
        shot, = out.glob('frame-*.png')
        shutil.copyfile(shot, out.parent/(demo+'.png'))
    write(out/'smoke.json',result)
    print(demo,result,flush=True)


def launch(demo,smoke):
    hybrid = demo in ('HybridVegetation','CalibratedMountain','FullMountain')
    out = SLOT/('reports' if smoke else 'vegetation')/(f'vegetation-{time.time_ns()}' if smoke else demo)
    scene,table,tile = prepare(demo,out)
    saved = out/'FullMountain.scene'
    native = demo=='FullMountain' and not smoke and saved.is_file()
    if native:
        scene=saved
    prefs = out/'prefs'
    prefs.mkdir(exist_ok=True)
    cfg = dict(ASSET_MAP=table,PROFILE='integrated',CAMERA_LIGHT=int(not hybrid),PRESET=9,QUALITY=2,
               EV=0,VSYNC=0,GEO_EVAL=0,GEO_DIRECT=1,GRASS_MODE=3,GRASS_VOXEL=1,GRASS_REAL=1,
               VG_ALLOCATOR=2,MESH_MIB=512,DISTRIBUTIONS=HOME/'assets/distributions',VEGETATION_TILE=tile)
    camera = [-105.47,32.24,16 if demo=='MixedVegetation' else 17,.22,3]
    actions = []
    if hybrid:
        camera = [-105.47,32.9,15,.34,5]
        cfg.update(COATING=1,GRASS_REFINEMENT=1)
        if demo=='FullMountain':
            if not smoke:
                camera=[0,2130,-320,1.45,6]
            cfg.update(SURFACE_EXECUTION=1,REVIEW_FOV=60)
            if native:
                del cfg['COATING']
            else:
                cfg.update(COATING_GRAPH='assets/materials/FullMountain.isograph',
                           FULL_MOUNTAIN=HOME/'assets/materials/FullMountain.bin')
        if demo=='CalibratedMountain':
            camera=[-99.4,35.9,14,.56,6]
            cfg.update(SPATIAL_PAIRS=1,SURFACE_EXECUTION=7,
                       COATING_GRAPH='assets/materials/SpatialMountain.isograph')
        actions = [sky(1,14)]
    elif demo=='VistaFlight':
        cfg.update(REVIEW_FOV=62)
        actions = flight()
    cmd = [HOME/'EditorDx12.exe','--no-splash','--scene',scene]
    if smoke:
        cfg.update(FIXED_REPLAY=1,GRASS_PROFILE=1,GRASS_TRACE=out/'grass.csv',MATERIAL_TRACE=out/'materials.csv')
        width = 1600 if hybrid else 768
        cmd += ['--headless-size',width,width*9//16,'--headless-camera',*camera[:3],
                '--headless-pitch',camera[3],'--headless-pivot',camera[4],
                '--exit-after-frame',460+WARMUP if hybrid else 315 if demo=='VistaFlight' else 96]
        if hybrid:
            actions += edit_smoke()
            cfg.update(GRASS_AUDIT=1,REVIEW_EXPORT=1,SCRIPT_CAPTURE_ONLY=1,FIELD_CASE='D')
            cmd += ['--capture-dir',out]
    else:
        cmd += ['--initial-camera',*camera]
    if actions:
        write(out/'actions.json',actions)
        cmd += ['--terrain-script',out/'actions.json']
    env = {k:v for k,v in os.environ.items() if not k.startswith('ISOLITH_')}
    if not smoke:
        for option in ('SURFACE_MATERIALS','GEOLOGICAL_BASE','GEO_VEGETATION'):
            name='ISOLITH_'+option
            if name in os.environ:
                env[name]=os.environ[name]
    env.update(APPDATA=str(prefs),LOCALAPPDATA=str(prefs),TMP=str(out),TEMP=str(out))
    env.update({'ISOLITH_'+k:str(v) for k,v in cfg.items()})
    print(demo,out,flush=True)
    with (out/'console.log').open('wb') as log:
        run = subprocess.run(list(map(str,cmd)), cwd=HOME, env=env, stdout=log, stderr=log,
                             timeout=420 if smoke else None)
    shutil.copyfile(HOME/'logs/engine.log',out/'engine.log')
    run.check_returncode()
    if smoke:
        verify(demo,out)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('demo',choices=DEMOS+('CalibratedMountain','FullMountain'))
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    if read(SLOT.with_suffix('.lease.json'))['state'].lower()!='benchmarking':
        parser.error('Use the adapter-locked launcher')
    launch(args.demo,args.smoke)

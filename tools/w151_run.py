"""From integration, under isolith_slot.ps1 benchmark. One native editor at a time."""
from pathlib import Path
import hashlib, json, os, shutil, subprocess, sys
from datetime import datetime

root=Path.cwd()
slot=root.parent
reports=slot/'reports'
def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def route(shots):
    # Same path and holds for every variant. Only the screenshot runs request RGB.
    actions=[]
    for f in range(35,111):
        if f in (35,49,65,81,97,110):
            if shots: actions.append(dict(op='capture',atFrame=f,label=str(f)))
            continue
        t=(f-35)/75
        # Pull back and climb through both mesh transitions, then approach.
        amount=1-abs(2*t-1)
        actions.append(dict(op='teleport',atFrame=f,eye=[-105.47+3*amount,32.24+amount*16,17-amount*24],
                            pitch=.22+amount*.25))
    return actions

def run(side,name):
    scene='MountainCaves' if 'caves' in name else 'Mountain'
    baseline=side=='control'
    paint='paint' in name
    shots='visual' in name or 'lod' in name
    demo=not name.startswith('grass')
    tree=slot/'workers/control' if baseline else root
    home=tree/'out/dev/src/editor'
    audit=name.startswith('audit')
    out=reports/('checks' if audit else side)/name
    out.mkdir(parents=True)
    prefs=out/'prefs'
    prefs.mkdir()
    env={k:v for k,v in os.environ.items() if not k.startswith('ISOLITH_')}
    env.update(APPDATA=str(prefs),LOCALAPPDATA=str(prefs),TEMP=str(prefs),TMP=str(prefs),
        ISOLITH_DRED='1',ISOLITH_ASSET_MAP=str(home/'assets.tsv'),ISOLITH_PROFILE='integrated',
        ISOLITH_CAMERA_LIGHT='1',ISOLITH_PRESET='9',ISOLITH_QUALITY='2',ISOLITH_EV='0',
        ISOLITH_VSYNC='0',ISOLITH_FIXED_REPLAY='1',ISOLITH_GEO_EVAL='1' if 'simple' in name else '0',ISOLITH_GEO_DIRECT='1',
        ISOLITH_GRASS_MODE='4' if 'lod' in name else '3',ISOLITH_GRASS_REAL='1',
        ISOLITH_VG_ALLOCATOR='2',ISOLITH_MESH_MIB='512',ISOLITH_GRASS_PROFILE='1',
        ISOLITH_GRASS_TRACE=str(out/'grass.csv'))
    if not baseline and not name.startswith('legacy'): env['ISOLITH_GRASS_VOXEL']='1'
    if 'stress' in name:
        env.update(ISOLITH_GRASS_MAX_PATCHES='1048576',ISOLITH_GRASS_DENSITY='90',
                   ISOLITH_GRASS_THIN_FLOOR='1',ISOLITH_GRASS_POOL_MIB0='576',
                   ISOLITH_GRASS_POOL_MIB1='224',ISOLITH_GRASS_POOL_MIB2='90',
                   ISOLITH_GRASS_CUBES_PER_FRAME='768')
    if demo:
        env.update(ISOLITH_DISTRIBUTIONS=str(slot/'Wave15Vegetation'/'library'),ISOLITH_MEADOW='1')
    if 'inspect' in name: env['ISOLITH_INSPECT_ASSET']='dist://FloweringGrass'
    if 'import' in name:
        if any((slot/'Wave15Vegetation/library').glob('*.isodist')):
            raise FileExistsError('Bake only into an empty library')
        env['ISOLITH_IMPORT_MEADOW']=str(root/'Wave15Vegetation')
    cam=[-105.47,32.24,17,.22,3]
    cmd=[home/'EditorDx12.exe','--no-splash','--scene','assets/scenes/'+scene+'.scene']
    if 'inspect' in name:
        cmd+=['--initial-camera',*cam,'--exit-after-frame',48]
    elif paint:
        env.update(ISOLITH_TRACE_INPUT='1',ISOLITH_VEGETATION_INPUT='1',
                   ISOLITH_SECTION_INPUT_TRACE=str(out/'input.csv'))
        cmd+=['--initial-camera',*cam,'--exit-after-frame',200]
        if name=='paint-timed': cmd+=['--save-after',197,'--save-scene',out/'Meadow.scene']
    else:
        frames=116
        if 'reload' in name:
            cmd[3]=str(reports/side/'paint-timed'/'Meadow.scene')
            frames=85
        elif 'entrance' in name:
            cam=[468,32,-349,.8,30]
            frames=80
        else:
            if audit:
                eyes=[cam[:3]]+[a['eye'] for a in route(False)]
                actions=[dict(op='cameraAudit',atFrame=25,label='outdoor',eyes=eyes,radii=[.22]*len(eyes))]
                frames=47
            elif 'stability' in name:
                # Move vertically into air, well outside the residency radius.
                frames=246
                actions=[dict(op='teleport',atFrame=f,eye=[-105.47,y,17],pitch=p)
                         for f,y,p in [(75,48,.65),(98,155,1.2),(142,32.24,.22)]]
            elif 'excavate' in name:
                actions=[
                    dict(op='capture',atFrame=49,label='before'),
                    dict(op='voxel',atFrame=55,layer=1410,order=100,dabs=[
                        dict(tool='subtract',radius=1.6,hardness=.8,strength=1,center=[-105.47+i,30.3,21.5])
                        for i in (-1,0,1)]),
                    dict(op='capture',atFrame=65,label='cut'),
                    dict(op='capture',atFrame=109,label='settled')]
            else:
                actions=route(shots)
                if 'saturation' in name:
                    if baseline: raise ValueError('Requires the layer editing script op')
                    # Intentional overlap across all nine independent species.
                    # This pressure case cannot serve as a visual quality reference.
                    names=['ShortGrass','TallGrass','Wildflower','FloweringGrass','Fern',
                           'Broadleaf','Shrub','DryGrass','Rock']
                    actions=[dict(op='distribution',name=species,density=1.,slope=[0,180],
                                  atFrame=10+i) for i,species in enumerate(names)]+actions
                    if 'native' not in name:
                        env.update(ISOLITH_GRASS_LOD0='7',ISOLITH_GRASS_LOD1='16')
            (out/'actions.json').write_text(json.dumps(actions))
            cmd+=['--terrain-script',out/'actions.json']
        cmd+=['--headless-size',*( (2560,1440) if '1440' in name else (1920,1080) ),'--headless-camera',*cam[:3],
              '--headless-pitch',cam[3],'--headless-pivot',cam[4],'--exit-after-frame',frames]
    cmd+=['--profile-dump',out/'profile.csv']
    if shots: cmd+=['--capture-dir',out]
    cmd=list(map(str,cmd))
    manifest=json.loads((home/'inputs.json').read_text())
    sha=subprocess.check_output(['git','-C',tree,'rev-parse','HEAD'],text=True).strip()
    if sha!=manifest['commit']: raise ValueError('Resolve the current checkout first')
    receipt=dict(command=cmd,start=datetime.now().isoformat(),commit=sha,exe=digest(Path(cmd[0])),
                 map=digest(home/'assets.tsv'),settings={k:v for k,v in env.items() if k.startswith('ISOLITH_')})
    (out/'run.json').write_text(json.dumps(receipt,indent=2))
    print(name,receipt['start'],flush=True)
    with (out/'console.log').open('wb') as stream:
        r=subprocess.run(cmd,cwd=home,env=env,stdout=stream,stderr=stream,timeout=600)
    for log in ('engine.log','dx12-session.log','dx12-errors.log'):
        src=home/'logs'/log
        if src.exists(): shutil.copyfile(src,out/log)
    text=(out/'engine.log').read_text(encoding='utf-8-sig',errors='replace')
    if r.returncode or 'Frame limit reached' not in text or '[error]' in text or '[critical]' in text:
        raise RuntimeError(f'{name} exit={r.returncode} check logs')
    if audit:
        checks=[json.loads(line.split('[CameraAudit] outdoor ',1)[1]) for line in text.splitlines()
                if '[CameraAudit] outdoor ' in line]
        (out/'audit.json').write_text(json.dumps(checks,indent=2))
        if len(checks)!=len(eyes) or not all(r['clear'] for r in checks):
            raise ValueError('Terrain clearance not confirmed')
    if not ('simple' in name and baseline) and not (out/'grass.csv').stat().st_size: raise ValueError('No grass data')
    if demo and not ('simple' in name and baseline):
        import csv
        with (out/'grass.csv').open() as f:
            trace=list(csv.DictReader(f))
        if not trace or int(trace[-1]['meshLayers'])!=10: raise ValueError('Missing distribution bindings')
    if paint:
        from w15_paint import analyze
        (out/'latency.json').write_text(json.dumps(analyze(out/'input.csv'),indent=2))
    receipt.update(exit=r.returncode,end=datetime.now().isoformat())
    (out/'run.json').write_text(json.dumps(receipt,indent=2))
    print('OK',name,receipt['end'],flush=True)
if __name__=='__main__':
    if sys.argv[1] not in ('control','voxel'): raise ValueError('Expected control or voxel')
    cases=sys.argv[2:]
    if 'matrix' in cases:
        cases.remove('matrix')
        cases += [f'{mode}{scene}-{light}-{y}' for y in (1080,1440)
                  for light in ('full','simple') for scene in ('','-caves') for mode in ('grass','mixed')]
    for name in cases:run(sys.argv[1],name)

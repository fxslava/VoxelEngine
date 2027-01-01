"""Assemble the two Wave 19 Native DX12 archives directly from verified sources."""
import argparse, hashlib, json, subprocess, zipfile, shutil
from pathlib import Path

REPO=Path(__file__).resolve().parents[1]
HOME=REPO/'out/dev/src/editor'
LAUNCH={
    'MountainVehicle':('Mountain','play'),
    'MountainCavesVehicle':('MountainCaves','play'),
    'VehiclePhysics':('Untitled','track'),
    'VehicleDiagnostics':('Mountain','diagnostics')
}

def launcher(scene,mode,dev):
    lines=['@echo off','setlocal','cd /d "%~dp0" || exit /b 1',
        'if not exist private mkdir private',
        *[f'set "{k}=%CD%\\private"' for k in ('LOCALAPPDATA','APPDATA','TEMP','TMP')],
        'set "ISOLITH_ASSET_MAP='+('%CD%\\assets.tsv' if dev else '')+'"',
        f'set "ISOLITH_VEHICLE={mode}"','set ISOLITH_PROFILE=integrated',
        'set ISOLITH_QUALITY=2','set ISOLITH_VG_ALLOCATOR=2','set ISOLITH_GEO_DIRECT=1',
        'set ISOLITH_CAMERA_LIGHT='+('1' if scene=='MountainCaves' else '0'),
        f'EditorApp.exe --scene assets/scenes/{scene}.scene %* --backend dx12',
        'exit /b %errorlevel%','']
    return '\r\n'.join(lines).encode('ascii')

def launchers(home):
    for name,pair in LAUNCH.items():
        (home/f'Launch{name}.cmd').write_bytes(launcher(*pair,True))

def digest(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def pack(stage,seed,track):
    rev=subprocess.check_output(['git','rev-parse','HEAD'],text=True,cwd=REPO).strip()
    inputs=json.loads((HOME/'inputs.json').read_text())
    if inputs['commit']!=rev: raise ValueError('Re-resolve the asset map at HEAD')
    files={p.relative_to(seed).as_posix():p for p in seed.rglob('*') if p.is_file()
           and not p.name.endswith('.cmd') and p.name!='wave4.json' and 'assets' not in p.relative_to(seed).parts}
    for path in ('shaders/nodes','assets/materials','assets/nodes'):
        for p in (HOME/path).rglob('*'):
            if p.is_file(): files[p.relative_to(HOME).as_posix()]=p
    for key,item in inputs['assets'].items():
        if key.startswith('assets/scenes/'):
            if key!='assets/scenes/Untitled.scene' and (track or not key.startswith(('assets/scenes/Mountain.','assets/scenes/MountainCaves.'))): continue
        elif not key.startswith(('assets/materials/','assets/branding/','assets/Default_','assets/DamagedHelmet.',
                                  'assets/sky/','assets/distributions/','assets/mountain_raw.')): continue
        if key.endswith('.isodist') and not (HOME/key).exists(): raise ValueError(key)
        files[key]=Path(item['source'])
    for p in [REPO/'tools/JoltPhysics-LICENSE.txt',REPO/'docs/w153-astronomy.md',*REPO.glob('docs/w19*.md')]:
        files[p.name]=p
    if not track and (stage/'Reports/vehicle-replay.jsonl').is_file():
        files['vehicle-replay.jsonl']=stage/'Reports/vehicle-replay.jsonl'
    hashes={}
    name='ISOLITH-Wave19-'+('TestTrack' if track else 'Native-DX12')+'.zip'
    with zipfile.ZipFile(stage/name,'x',zipfile.ZIP_DEFLATED,compresslevel=1) as archive:
        for key,p in sorted(files.items()):
            sha=digest(p)
            oid=inputs['assets'].get(key,{}).get('oid','')
            if len(oid)==64 and sha!=oid: raise ValueError('Payload differs from verified object '+key)
            hashes[key]=sha
            archive.write(p,key)
        for title,pair in LAUNCH.items():
            if track and title!='VehiclePhysics': continue
            key=f'Launch{title}.cmd'
            body=launcher(*pair,False)
            archive.writestr(key,body)
            hashes[key]=hashlib.sha256(body).hexdigest()
        archive.writestr('config/distribution.json',json.dumps(dict(revision=rev,cuda='OFF',
            configuration='Release',sha256=hashes),indent=2))
    print(name,len(hashes),(stage/name).stat().st_size,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',type=Path)
    parser.add_argument('seed',type=Path)
    parser.add_argument('--tape',type=Path)
    args=parser.parse_args()
    args.stage.mkdir(parents=True,exist_ok=False)
    reports=args.stage/'Reports'
    reports.mkdir()
    if args.tape: shutil.copyfile(args.tape,reports/'vehicle-replay.jsonl')
    for p in REPO.glob('docs/w19*.md'): shutil.copyfile(p,reports/p.name)
    for title in LAUNCH:
        name=f'Launch{title}.cmd'
        target='ISOLITH-Wave19-Native-DX12'
        (args.stage/name).write_bytes(('\r\n'.join(['@echo off','setlocal','cd /d "%~dp0" || exit /b 1',
            f'if not exist "{target}\\{name}" (echo Extract {target}.zip to {target} first. & exit /b 1)',
            f'call "{target}\\{name}" %*','exit /b %errorlevel%',''])).encode('ascii'))
    for track in (True,False): pack(args.stage,args.seed,track)


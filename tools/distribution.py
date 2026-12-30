"""Build the canonical editors from the pinned scene pack and fresh Release outputs."""
import hashlib, json, os, re, shutil, subprocess, sys, zipfile
from pathlib import Path
from distribution_symbols import symbol_map
from cine_validate import chamber
from lighting_replay import chamber as original_chamber

repo = Path(__file__).resolve().parents[1]
def git(*args):
    return subprocess.check_output(['git',*args],cwd=repo,text=True).strip()

def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def files(root):
    return {f.relative_to(root).as_posix():sha(f) for f in sorted(root.rglob('*')) if f.is_file()}

def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2)+'\n',encoding='utf8')

def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def check(ok,why):
    if not ok:
        raise RuntimeError(str(why))

def copy(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(src,dst)

def command(path,lines):
    path.write_text('\n'.join(['@echo off','setlocal','cd /d "%~dp0" || exit /b 1',*lines,'exit /b %errorlevel%','']),encoding='ascii')

# Arguments after the scene path belong to the editor. Only demo commands override the look.
launches = {
    'Editor':('Foundry','',0),'CUDA':('Foundry','',0),'DX12':('Foundry','',0),
    'Mountain':('MountainVirtual','92 162 -350 0 40',0),
    'MountainCaves':('MountainCaves','-304.6875 -42.1875 -171.875 0 8',0),
    'Canyon':('Canyon','0 544 -28 0.55 30',0),
    'SplineGallery':('SplineGallery','101 222 -484 0.62 165',0),
    'Gallery':('Gallery','92 162 -284 0 40',0),
    'LongRun':('LongRun','0 140 -54 0.1 40',0),
    'CinematicMountainCaves':('MountainCaves','468 32 -349 0.80 30',9),
    'CinematicCaves':('MountainCaves','465 0 -340 -0.22 12',8),
    'CinematicCanyon':('Canyon','0 544 -28 0.1 30',9),
    'MistyCanyon':('Canyon','365 559 -570 0.105 30',4),
    'CinematicMountain':('MountainVirtual','92 260 -530 0.29 40',9),
    'CinematicSplines':('SplineGallery','101 200 -468 0.52 165',3),
    'NeutralModeling':('Canyon','0 544 -28 0.1 30',1),
}

def release_assets(inputs, revision):
    """Only copy inputs named by HEAD, even when supplied via a private resolver map."""
    manifest=read(inputs) if inputs.is_file() else None
    if manifest:
        check(manifest['commit']==revision, 'Resolve the asset map again at this commit')
    tracking={}
    for line in git('ls-tree','-r','HEAD','--','assets').splitlines():
        meta,key=line.split('\t',1)
        tracking[key]=meta.split()[2]
    # Stock Mountain replaces the historical virtual copy. Its old terrain
    # is already bundled for LongRun. Import-only source images stay offline.
    required={k for k in read(repo/'tools/distribution-assets.json') if not k.startswith('MountainVirtual.')}
    required.update(('Mountain.scene','Mountain.w6.json'))
    names={'assets/scenes/'+k for k in required}
    names.update(k for k in tracking if k.startswith(('assets/Default_', 'assets/DamagedHelmet.',
                                                      'assets/branding/', 'assets/materials/')))
    names.add('assets/mountain_raw.r32')
    names.update(k for k in tracking if k.startswith('assets/distributions/') and
                 k.endswith(('.isodist','.isotile','.f32')))
    names.add('assets/sky/astronomy.bin')
    check(len([n for n in names if n.endswith('.isodist')])==9,'Incomplete Vista library')
    check({'assets/distributions/meadow-0-1024.isotile','assets/distributions/Mountain.grass.f32'}<=names,
          'Missing Mountain tiles or height seed')
    sources, hashes={},{}
    for key in sorted(names):
        blob=tracking[key]
        entry=manifest['assets'][key] if manifest else None
        path=Path(entry['source']) if entry else inputs/key.removeprefix('assets/')
        check(path.is_file(),f'Missing release asset {key}')
        data=subprocess.check_output(['git','cat-file','blob',blob],cwd=repo)
        pointer=re.fullmatch(rb'version https://git-lfs.github.com/spec/v1\noid sha256:([a-f0-9]{64})\nsize (\d+)\n?',data)
        if pointer:
            oid=pointer[1].decode()
            check(path.stat().st_size==int(pointer[2]),f'Wrong LFS size for {key}')
            # The digest of each actual packaged copy is checked against this OID.
            hashes[key]=oid
        else:
            oid=blob
            check(git('hash-object','--path='+key,str(path))==oid,f'Git input differs from HEAD: {key}')
            hashes[key]=sha(path)
        if entry:
            check(entry['oid']==oid, f'Stale object ID for {key}')
        sources[key]=path
    return sources, hashes


def release_launches():
    # Keep the older "launches" table for the historical evaluation scripts.
    pose='0 69.94 -30 0.30 6'
    result=dict(launches, Foundry=('Foundry','',0))
    for key in ('Editor','DX12','Mountain','MountainP7a','MountainCaves','MountainCavesP7a'):
        result[key]=('MountainCaves' if 'Caves' in key else 'Mountain',pose,0)
    for key in ('Editor','DX12','Mountain','MountainP7a','Baker'):
        result[key]=('Mountain','-105.47 32.24 17 .22 3',0)
    result['CinematicMountain']=('Mountain',*launches['CinematicMountain'][1:])
    return result


def assemble(root,inputs,dx_build=repo/'out/w4-dx',cu_build=repo/'out/w4-cu'):
    revision=git('rev-parse','HEAD')
    version=re.search(r'project\(DX12App VERSION ([0-9.]+)',(repo/'CMakeLists.txt').read_text(encoding='utf-8-sig'))[1]
    check(not git('status','--porcelain'), 'Commit the tested runtime and packaging tools first')
    sources,asset_hashes=release_assets(inputs,revision)
    write(root/'Reports/runtime.json',dict(runtime=revision,tooling=revision,version=version))
    scenes={k.removeprefix('assets/scenes/'):p for k,p in sources.items() if k.startswith('assets/scenes/')}
    expected={k:asset_hashes['assets/scenes/'+k] for k in scenes}
    for k in expected:
        if k.endswith('.scene'):
            scene=read(scenes[k])
            snap=scene.get('voxelSnapshot')
            folder=Path(k).stem+'.layers/'
            if snap:
                folder+=snap['id']+'/'
                for file,meta in snap['files'].items():
                    check((folder+file) in scenes and scenes[folder+file].stat().st_size==meta['bytes'],k)
            for entity in scene.get('entities',[]):
                if entity.get('voxelLayer',{}).get('source'):
                    check(folder+entity['uuid']+'.voxel' in scenes,k)
        if k.endswith('.w6.json'):
            check(read(scenes[k])['field'] in expected,k)
    mountain=read(scenes['Mountain.scene'])
    check(read(scenes['Mountain.w6.json'])==mountain['virtualMaterial'],'Mountain recipe mismatch')
    for row in mountain['proceduralMaterials']['distributions']:
        if row['uri'].startswith('dist://'):
            check('assets/distributions/'+row['uri'][7:]+'.isodist' in sources,row['uri'])
    caves=read(scenes['MountainCaves.scene'])
    for channel in ('voxelColormap','voxelMasks'):
        check(caves[channel]['file'] in scenes,channel)
    launches=release_launches()
    check(all(scene+'.scene' in expected for scene,_,_ in launches.values()),'Missing launch scene')
    write(root/'Assets/Environments/launches.json',launches)
    write(root/'Assets/Materials/fields.json',{k:h for k,h in expected.items() if k.endswith(('.w6f','.w6.json'))})
    write(root/'Assets/Scenes/catalog.json',dict(relativeTo='../../Portable/assets/scenes',sha256=expected))
    for k in expected:
        if k.endswith(('.scene','.json','.w6f')):
            copy(scenes[k],root/'Assets'/('Scenes' if k.endswith('.scene') else 'Materials')/k)
    copy(repo/'src/editor/input/cinematicPresets.h',root/'Assets/Environments/cinematicPresets.h')
    field=sha(repo/'research/uhd630/fields/granite/Mountain.vvf')
    for name,runtime,flag in [('DX12',dx_build,'OFF'),('Portable',cu_build,'ON')]:
        package=root/name
        info=read(package/'config/wave4.json')
        check(info['revision']==revision and info['cuda']==flag and info['configuration']=='Release',name)
        check('CMAKE_PROJECT_VERSION:STATIC='+version in (runtime/'CMakeCache.txt').read_text(encoding='utf-8-sig').splitlines(),version)
        (package/'config/wave4.json').unlink()
        for key,path in sources.items():
            if not (package/key).exists():
                copy(path,package/key)
        check(sha(package/'shaders/Mountain.vvf')==field,'Stale Mountain.vvf')
        for shader in ('geoBakeP7a.hlsl','geoGeneratorP7a.hlsli'):
            check((package/'shaders'/shader).is_file(),shader)
        for exe in package.glob('*.exe'):
            check(sha(exe)==sha(runtime/'src/editor'/exe.name),exe)
            pdb=exe.with_suffix('.pdb').name
            copy(runtime/'src/editor'/pdb,root/'Symbols'/name/pdb)
            if name=='DX12':
                check(not re.search(rb'(nvcuda|cudart|nvrtc|nvptxcompiler)[a-z0-9_]*\.dll\x00',exe.read_bytes(),re.I),exe)
        check(bool(list(package.rglob('*.ptx')))==(name=='Portable')==(package/'EditorCuda.exe').is_file(),name)
        for key,(scene,pose,preset) in launches.items():
            if name=='DX12' and key=='CUDA':
                continue
            backend='cuda' if key=='CUDA' else 'dx12'
            cmd='Launch'+key+'.cmd'
            opts=' --initial-camera '+pose if pose else ''
            overrides=['set ISOLITH_ADAPTIVE=1',f'set ISOLITH_PRESET={preset}','set ISOLITH_STAGE=','set ISOLITH_VIEW=0','set ISOLITH_DIAGNOSTIC=0','set ISOLITH_EV=','set ISOLITH_CAMERA_LIGHT='] if preset else []
            if scene=='Mountain' and not preset:
                overrides.extend(['set "ISOLITH_PROFILE=integrated"','set "ISOLITH_VG_ALLOCATOR=2"',
                                  'set "ISOLITH_MESH_MIB=512"','set "ISOLITH_QUALITY=2"',
                                  'set "ISOLITH_CAMERA_LIGHT=0"','set "ISOLITH_GEO_DIRECT=1"'])
            if key=='Baker':
                overrides.append('set "ISOLITH_INSPECT_ASSET=dist://FloweringGrass"')
            if key.endswith('P7a'):
                overrides.append('set "ISOLITH_GEO_GENERATOR=P7a"')
            command(package/cmd,[*overrides,f'EditorApp.exe --scene assets/scenes/{scene}.scene{opts} %* --backend {backend}'])
            if (key=='DX12')==(name=='DX12'):
                command(root/cmd,[f'call "{name}\\{cmd}" %*'])
        for cmd,actions,count in [('ReplaySunShaft',chamber(),686),('ReplayLightingChamber',original_chamber(),841)]:
            write(package/f'config/{cmd}.json',actions)
            backend='dx12'
            command(package/(cmd+'.cmd'),['set ISOLITH_ADAPTIVE=1','set "target=captures\\chamber-%RANDOM%-%RANDOM%"','mkdir "%target%" || exit /b 1',
                f'EditorApp.exe --backend {backend} --no-splash --scene assets/scenes/MountainCaves.scene --headless-size 1280 720 --headless-camera 92 162 -275 --headless-pitch 0.08 --headless-pivot 12 --terrain-script config/{cmd}.json --exit-after-frame {count} --capture-dir "%target%"'])
            command(root/(cmd+'.cmd'),[f'call "Portable\\{cmd}.cmd"'])
        for doc in ['cinematic-atmosphere.md','cinematic-controls.md','cinematic-effects.md','distribution.md']:
            copy(repo/'docs'/doc,package/doc)
        for doc in sorted((repo/'docs').glob('w153*.md')):
            copy(doc,package/doc.name)
        copy(repo/'tools/JoltPhysics-LICENSE.txt',package/'JoltPhysics-LICENSE.txt')
        copy(repo/'tools/CreateProject.cmd',package/'CreateProject.cmd')
        hashes=files(package)
        for k,h in asset_hashes.items():
            check(hashes[k]==h,k)
        write(package/'config/distribution.json',dict(version=version,revision=revision,cuda=flag,configuration='Release',sha256=hashes))
        archive=root/'Packages'/f'ISOLITH-{version}-{name}.zip'
        archive.parent.mkdir(exist_ok=True)
        with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
            for file in sorted(package.rglob('*')):
                if file.is_file():
                    z.write(file,file.relative_to(package).as_posix())
        print(name,version,len(hashes),'files',flush=True)
    write(root/'Reports/symbols.json',symbol_map(root))
    copy(repo/'docs/distribution.md',root/'README.md')

def seal(root):
    info=read(root/'Portable/config/distribution.json')
    version=info['version']
    for name in ['DX12','Portable']:
        item=read(root/name/'config/distribution.json')
        check(item['version']==version and item['revision']==info['revision'],name)
    manifest=root/'build-manifest.json'
    sums=root/'SHA256SUMS.txt'
    data={k:h for k,h in files(root).items() if k not in [manifest.name,sums.name,'latest.json']}
    write(manifest,dict(product='ISOLITH Editor',version=version,configuration='Release',commit=info['revision'],
          runtimeSource=read(root/'Reports/runtime.json')['runtime'],symbols=read(root/'Reports/symbols.json'),
          installer=read(root/'Installer/receipt.json'),sha256=data))
    data[manifest.name]=sha(manifest)
    write(root/'latest.json',dict(version=version,commit=info['revision'],directory='.',manifest=manifest.name,
        sha256=data[manifest.name],launcher='LaunchEditor.cmd',demo='LaunchCinematicMountainCaves.cmd'))
    data['latest.json']=sha(root/'latest.json')
    sums.write_text(''.join(f'{h}  {k}\n' for k,h in sorted(data.items())),encoding='utf8')

if __name__=='__main__':
    action,root,*args=sys.argv[1:]
    if action=='assemble':
        assemble(Path(root),*map(Path,args))
    elif action=='seal':
        seal(Path(root))
    else:
        raise SystemExit('Specify assemble or seal')

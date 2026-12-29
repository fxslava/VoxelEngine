"""Package the verified DX12 runtime from package_wave4.ps1 plus the Wave 9 data."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

from distribution import check, command, git, read, repo, sha, write
from w9_map import mapped

# Partition payloads between independently runnable ZIP64 editions. Keep
# historical frozen scenes with the exact source identified by migration.
EDITIONS = {
    'Mountain': ['Mountain','voxelized','CraterLandscape','Big','Foundry','Untitled','test','rock_smoke'],
    'MountainCaves': ['MountainCaves','voxelized_rebake','Canyon','Gallery','LongRun',
                      'MountainVirtual','Section','SplineGallery']
}


def package(runtime, migration, stage):
    revision=git('rev-parse','HEAD')
    check(not git('status','--porcelain'), 'Dirty integration')
    build=read(runtime/'config/wave4.json')
    check(build['revision']==revision and build['cuda']=='OFF' and build['configuration']=='Release',build)
    for name,value in build['sha256'].items():
        check(sha(runtime/name)==value.lower(),name)
    inputs=mapped(repo/'out/dev/src/editor',migration)
    report=read(migration/'migration.json')
    check(report['defaultLod']==2,'Evaluation defaults to L2')
    all_scenes=set(report['scenes'])
    check({f'assets/scenes/{name}.scene' for group in EDITIONS.values() for name in group}==
          {name for name in all_scenes if name.startswith('assets/')},'Incomplete editions')
    stage.mkdir(parents=True,exist_ok=False)
    for scene,group in EDITIONS.items():
        name='ISOLITH-Wave9-'+scene
        sources={k:runtime/k for k in build['sha256'] if not k.startswith('assets/scenes/')}
        sources['JoltPhysics-LICENSE.txt']=repo/'tools/JoltPhysics-LICENSE.txt'
        for doc in (repo/'docs').glob('w9*.md'):
            sources[doc.name]=doc
        for key in sorted(all_scenes):
            if key.startswith('tests/'):
                if scene!='Mountain': continue
            elif Path(key).stem not in group:
                continue
            entry=report['scenes'][key]
            sources[key]=inputs[key]
            mask=Path(key).with_name(entry['dataset']).as_posix()
            sources[mask]=inputs[mask]
            if 'colormap' in entry:
                field=Path(key).with_name(entry['colormap']).as_posix()
                sources[field]=inputs[field]
            for sidecar in entry['sidecars']:
                if sidecar.startswith('assets/scenes/'):
                    sources[sidecar]=inputs[sidecar]
        # L3 has a separate launch descriptor sharing the existing immutable
        # geometry through the same logical scene name in a private asset map.
        sources['assets/scenes/Mountain.L3.vvm']=migration/'assets/scenes/Mountain.L3.vvm'
        if 'colormap' in report:
            color='assets/scenes/Mountain.Color.L3.vvc'
            check(sha(migration/color)==report['datasets']['Mountain.Color.L3']['sha256'],color)
            sources[color]=migration/color
        hashes={}
        with zipfile.ZipFile(stage/(name+'.zip'),'x',allowZip64=True) as archive:
            for key,source in sorted(sources.items()):
                hashes[key]=sha(source)
                archive.write(source,key,compress_type=zipfile.ZIP_DEFLATED if key.endswith(".vta") else zipfile.ZIP_STORED,compresslevel=1)
            def embed(key,text):
                data=text.replace('\n','\r\n').encode('ascii')
                hashes[key]=hashlib.sha256(data).hexdigest()
                archive.writestr(key,data)
            for level in [2,3]:
                # The editor resolves real files before a map. Alternate
                # descriptor gets its own relative layer paths via a tiny map.
                target=f'assets/scenes/{scene}.scene'
                lines=['@echo off','setlocal','cd /d "%~dp0" || exit /b 1',
                       'for /f "tokens=1 delims==" %%v in (\'set ISOLITH_ 2^>nul\') do set "%%v="',
                       'set "ISOLITH_PRESET=9"','set "ISOLITH_QUALITY=2"','set "ISOLITH_MASK_MODE=2"',
                       'set "ISOLITH_CAMERA_LIGHT=1"','set "ISOLITH_VSYNC=0"']
                if level==3:
                    doc=read(sources[target])
                    doc['voxelMasks']['file']='Mountain.L3.vvm'
                    if 'voxelColormap' in doc:
                        doc['voxelColormap']['file']='Mountain.Color.L3.vvc'
                    target=f'assets/scenes/{scene}L3.scene'
                    embed(target,json.dumps(doc,indent=2))
                    lines+=['set "ISOLITH_ASSET_MAP=%CD%\\L3.tsv"']
                    aliases=[]
                    for key in sorted(sources):
                        if key.startswith('assets/scenes/'+scene+'.layers/') or key=='assets/scenes/'+scene+'.w6.json':
                            alias=key.replace('/'+scene+'.','/'+scene+'L3.')
                            aliases.append(f'{alias}\t{key}\n')
                    embed('L3.tsv',''.join(aliases))
                lines+=[f'EditorApp.exe --scene {target} --initial-camera -250 215 -290 0.8 30 --show-sculpt %* --backend dx12',
                        'exit /b %errorlevel%','']
                embed(f'Launch{scene}L{level}.cmd','\n'.join(lines))
            archive.writestr('config/build.json',json.dumps(dict(commit=revision,scenes=group,sha256=hashes),indent=2))
        write(stage/'Reports'/(scene+'.json'),hashes)
        command(stage/('Launch'+scene+'.cmd'),[
            f'if not exist "{name}\\Launch{scene}L2.cmd" (',
            '  powershell.exe -NoProfile -NonInteractive -Command "Add-Type -AssemblyName System.IO.Compression.FileSystem; '
            f"[IO.Compression.ZipFile]::ExtractToDirectory((Resolve-Path '{name}.zip').Path,(Join-Path $PWD '{name}'))\" || exit /b 1",
            ')',f'call "{name}\\Launch{scene}L2.cmd" %*'])
        print(name,len(hashes),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('runtime','migration','stage'):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    package(args.runtime.resolve(),args.migration.resolve(),args.stage.resolve())

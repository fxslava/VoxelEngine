"""Stage the tested Release editor and pinned scene editions with the offline report."""
from pathlib import Path
import argparse
import hashlib
import zipfile
from distribution import check,command,copy,git,launches,read,repo,sha,write


def package(source,stage,develop_assets=None):
    revision=git('rev-parse','HEAD')
    check(not git('status','--porcelain'), 'Commit review tools before packaging')
    if develop_assets:
        check(git('rev-parse','develop')==revision, 'Expected develop at the integration tip')
        build=read(source/'config/wave4.json')
        check(build['revision']==revision and build['cuda']=='OFF' and build['configuration']=='Release',build['revision'])
        check('CMAKE_PROJECT_VERSION:STATIC=0.8.3' in (repo/'out/w4-dx/CMakeCache.txt').read_text().splitlines(),
              'Expected Release 0.8.3')
        for path,digest in build['sha256'].items():
            check(sha(source/path)==digest.lower(),path)
        receipt=dict(commit=revision,cuda=False,release=True,sha256=sha(source/'EditorDx12.exe'),version='0.8.3')
        write(source/'config/build.json',receipt)
        copy(repo/'tools/JoltPhysics-LICENSE.txt',source/'JoltPhysics-LICENSE.txt')
        for scene in ('Canyon','MountainCaves'):
            lines=['set ISOLITH_CAMERA_LIGHT=1'] if scene=='MountainCaves' else []
            command(source/('Launch'+scene+'.cmd'),[*lines,
                    f'EditorApp.exe --scene assets/scenes/{scene}.scene --initial-camera {launches[scene][1]} %* --backend dx12'])
    else:
        receipt=read(source/'config/build.json')
        check((stage/'index.html').exists() and (stage/'Timeline.html').exists(),'Missing review')
    check(not git('diff','--name-only',receipt['commit'],revision,'--','src','cmake','CMakeLists.txt','assets'),
          'Rebuild and retest after changing runtime sources')
    check(not receipt['cuda'] and receipt['release'] and receipt['sha256']==sha(source/'EditorDx12.exe'),receipt)
    runtime=repo/'out/w4-dx/src/editor'
    for binary in ['EditorApp.exe','EditorDx12.exe']:
        check(sha(runtime/binary)==sha(source/binary), binary)
    for shader in (repo/'src/shaders').glob('*.hlsl*'):
        check(sha(shader)==sha(source/'shaders'/shader.name),shader.name)
    pinned=read(repo/'tools/distribution-assets.json')
    scenes=(develop_assets or source/'assets')/'scenes'
    if develop_assets:
        check(sha(source/'assets/scenes/Foundry.scene')==pinned['Foundry.scene'],'Foundry')
        copy(repo/'docs/release-0.8.3.md',stage/'README.md')
        copy(repo/'docs/release-0.8.3.md',stage/'Reports/release-0.8.3.md')
    write(stage/'Reports/provenance.json',dict(revision=revision,tested=receipt))
    for doc in ('wave83','w83-allocator','w83-batching','w83-vertices','w83-results'):
        copy(repo/'docs'/(doc+'.md'),stage/'Reports'/(doc+'.md'))
    for scene in ('Canyon','MountainCaves'):
        required={name for name in pinned if name.startswith(scene+'.')}
        recipe=scenes/(scene+'.w6.json')
        if recipe.exists() and read(recipe).get('field'):
            required.add(read(recipe)['field'])
        for name in required:
            check(name in pinned and sha(scenes/name)==pinned[name],name)
        basename=('ISOLITH-0.8.3-' if develop_assets else 'ISOLITH-83-')+scene
        common=['set "ISOLITH_PROFILE=integrated"','set "ISOLITH_MESH_MIB=512"',
                'set "ISOLITH_VERTEX_EQUAL_DETAIL=1"','set "ISOLITH_VG_HEADROOM=0"']
        hashes={}
        with zipfile.ZipFile(stage/(basename+'.zip'),'x',zipfile.ZIP_DEFLATED,compresslevel=1) as archive:
            if develop_assets:
                for key in sorted(required):
                    hashes['assets/scenes/'+key]=pinned[key]
                    archive.write(scenes/key,'assets/scenes/'+key)
            for path in sorted(source.rglob('*')):
                if not path.is_file():
                    continue
                name=path.relative_to(source).as_posix()
                if name.startswith('logs/') or name.endswith('.cmd') and name not in (
                        'LaunchEditor.cmd','LaunchDX12.cmd','Launch'+scene+'.cmd'):
                    continue
                if name.startswith('assets/scenes/') and not name.startswith('assets/scenes/Foundry.'):
                    if name.removeprefix('assets/scenes/') not in required:
                        continue
                check(not name.lower().endswith('.ptx') and name!='EditorCuda.exe',name)
                check(name not in hashes,'Duplicate '+name)
                hashes[name]=sha(path)
                archive.write(path,name)
            check(all('assets/scenes/'+name in hashes for name in required),scene+' incomplete')
            for preset,format_bytes,allocator in [('Evaluate',24,2),('Control',60,0)]:
                # Evaluate exercises the merged integrated defaults. Control remains pinned.
                options=[] if develop_assets and preset=='Evaluate' else [
                    f'set "ISOLITH_VERTEX_BYTES={format_bytes}"',f'set "ISOLITH_VG_ALLOCATOR={allocator}"']
                lines=['@echo off','setlocal','cd /d "%~dp0" || exit /b 1',
                       'for /f "tokens=1 delims==" %%v in (\'set ISOLITH_ 2^>nul\') do set "%%v="',
                       *common,*options,
                       'call Launch'+scene+'.cmd %*','exit /b %errorlevel%','']
                data='\r\n'.join(lines).encode('ascii')
                hashes[preset+'.cmd']=hashlib.sha256(data).hexdigest()
                archive.writestr(preset+'.cmd',data)
                command(stage/(preset+scene+'.cmd'),[
                    'if not exist "'+basename+'\\'+preset+'.cmd" (',
                    '  powershell.exe -NoProfile -NonInteractive -Command "Expand-Archive -LiteralPath '+
                    "'"+basename+".zip' -DestinationPath '"+basename+"' -ErrorAction Stop"+'" || exit /b 1',
                    ')', 'call "'+basename+'\\'+preset+'.cmd" %*'])
            if develop_assets:
                command(stage/('Launch'+scene+'.cmd'),['call Evaluate'+scene+'.cmd %*'])
            for doc in sorted((stage/'Reports').glob('*.md')):
                archive.write(doc,doc.name)
                hashes[doc.name]=sha(doc)
        write(stage/'Reports'/(scene+'.json'),hashes)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('stage',type=Path)
    parser.add_argument('--develop-assets',type=Path,help='Package merged 0.8.3 from a fresh DX12-only package_wave4 stage and pinned assets')
    args=parser.parse_args()
    package(args.source.resolve(),args.stage.resolve(),args.develop_assets)

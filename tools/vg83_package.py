"""Stage the tested Release editor and pinned scene editions with the offline report."""
from pathlib import Path
import argparse
import hashlib
import zipfile
from distribution import check,command,copy,git,read,repo,sha,write


def package(source,stage):
    revision=git('rev-parse','HEAD')
    receipt=read(source/'config/build.json')
    check(not git('status','--porcelain'), 'Commit review tools before packaging')
    check(not git('diff','--name-only',receipt['commit'],revision,'--','src','cmake','CMakeLists.txt','assets'),
          'Rebuild and retest after changing runtime sources')
    check(not receipt['cuda'] and receipt['release'] and receipt['sha256']==sha(source/'EditorDx12.exe'),receipt)
    check((stage/'index.html').exists() and (stage/'Timeline.html').exists(),'Missing review')
    runtime=repo/'out/w4-dx/src/editor'
    for binary in ['EditorApp.exe','EditorDx12.exe']:
        check(sha(runtime/binary)==sha(source/binary), binary)
    for shader in (repo/'src/shaders').glob('*.hlsl*'):
        check(sha(shader)==sha(source/'shaders'/shader.name),shader.name)
    pinned=read(repo/'tools/distribution-assets.json')
    write(stage/'Reports/provenance.json',dict(revision=revision,tested=receipt))
    for doc in ('wave83','w83-allocator','w83-batching','w83-vertices','w83-results'):
        copy(repo/'docs'/(doc+'.md'),stage/'Reports'/(doc+'.md'))
    for scene in ('Canyon','MountainCaves'):
        required={name for name in pinned if name.startswith(scene+'.')}
        recipe=source/'assets/scenes'/(scene+'.w6.json')
        if recipe.exists() and read(recipe).get('field'):
            required.add(read(recipe)['field'])
        for name in required:
            check(name in pinned and sha(source/'assets/scenes'/name)==pinned[name],name)
        basename='ISOLITH-83-'+scene
        common=['set "ISOLITH_PROFILE=integrated"','set "ISOLITH_MESH_MIB=512"',
                'set "ISOLITH_VERTEX_EQUAL_DETAIL=1"','set "ISOLITH_VG_HEADROOM=0"']
        hashes={}
        with zipfile.ZipFile(stage/(basename+'.zip'),'x',zipfile.ZIP_DEFLATED,compresslevel=1) as archive:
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
                check(not name.lower().endswith('.ptx'),name)
                hashes[name]=sha(path)
                archive.write(path,name)
            check(all('assets/scenes/'+name in hashes for name in required),scene+' incomplete')
            for preset,format_bytes,allocator in [('Evaluate',24,2),('Control',60,0)]:
                lines=['@echo off','setlocal','cd /d "%~dp0" || exit /b 1',
                       'for /f "tokens=1 delims==" %%v in (\'set ISOLITH_ 2^>nul\') do set "%%v="',
                       *common,f'set "ISOLITH_VERTEX_BYTES={format_bytes}"',f'set "ISOLITH_VG_ALLOCATOR={allocator}"',
                       'call Launch'+scene+'.cmd %*','exit /b %errorlevel%','']
                data='\r\n'.join(lines).encode('ascii')
                hashes[preset+'.cmd']=hashlib.sha256(data).hexdigest()
                archive.writestr(preset+'.cmd',data)
                command(stage/(preset+scene+'.cmd'),[
                    'if not exist "'+basename+'\\'+preset+'.cmd" (',
                    '  powershell.exe -NoProfile -NonInteractive -Command "Expand-Archive -LiteralPath '+
                    "'"+basename+".zip' -DestinationPath '"+basename+"' -ErrorAction Stop"+'" || exit /b 1',
                    ')', 'call "'+basename+'\\'+preset+'.cmd" %*'])
            for doc in sorted((stage/'Reports').glob('*.md')):
                archive.write(doc,doc.name)
                hashes[doc.name]=sha(doc)
        write(stage/'Reports'/(scene+'.json'),hashes)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('stage',type=Path)
    args=parser.parse_args()
    package(args.source.resolve(),args.stage.resolve())

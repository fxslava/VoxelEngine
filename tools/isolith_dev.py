"""Resolve a checkout's committed inputs. No smudge, downloads, links or scene copies."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess


def git(*args):
    return subprocess.check_output(['git', *args])


def resolve(runtime=None):
    if runtime is None:
        runtime = Path('out/dev/src/editor').resolve()
    primary = Path(git('worktree','list','--porcelain').decode().splitlines()[0][9:])
    media = Path(next(line[14:] for line in git('lfs','env').decode().splitlines()
                      if line.startswith('LocalMediaDir=')))
    objects, inputs = {}, {}
    for entry in git('ls-tree','-rz','HEAD','assets').decode().split('\0'):
        if not entry:
            continue
        meta, name = entry.split('\t',1)
        blob = meta.split()[2]
        data = git('cat-file','blob',blob)
        path = primary/name
        ptr = re.fullmatch(rb'version https://git-lfs.github.com/spec/v1\noid sha256:([a-f0-9]{64})\nsize (\d+)\n?',data)
        if ptr:
            oid = ptr[1].decode()
            if oid not in objects:
                for source in (path, media/oid[:2]/oid[2:4]/oid):
                    if source.is_file() and source.stat().st_size == int(ptr[2]):
                        with source.open('rb') as stream:
                            if hashlib.file_digest(stream,'sha256').hexdigest() == oid:
                                objects[oid] = source
                                break
                else:
                    raise ValueError(f'Missing or corrupt LFS object {oid} for {name}')
            path = objects[oid]
        else:
            oid = blob
            # A feature branch may add a small scene recipe before the primary
            # checkout contains it. Keep the committed blob out of assets/ so a
            # private scene save can still override the read-only mapping.
            if name.endswith('.w6.json') and not path.exists() and len(data) <= 65536:
                path = runtime/'recipes'/f'{blob}.w6.json'
                path.parent.mkdir(parents=True, exist_ok=True)
                if not path.exists():
                    with path.open('xb') as recipe:
                        recipe.write(data)
                if path.read_bytes() != data:
                    raise ValueError(f'Corrupt private recipe: {path}')
            elif not path.is_file() or git('-C',str(primary),'hash-object','--path='+name,name).decode().strip()!=blob:
                raise ValueError(f'Primary asset differs from HEAD: {name} ({blob})')
        inputs[name] = dict(source=str(path),oid=oid)
    return inputs


def prepare(runtime):
    inputs = resolve(runtime)
    runtime.mkdir(parents=True,exist_ok=True)
    (runtime/'assets/scenes').mkdir(parents=True,exist_ok=True)
    (runtime/'assets.tsv').write_text(''.join(f"{key}\t{item['source']}\n" for key,item in inputs.items()),encoding='utf8')
    (runtime/'inputs.json').write_text(json.dumps(dict(commit=git('rev-parse','HEAD').decode().strip(),
                                                      assets=inputs),indent=2))
    for scene in ('Canyon','MountainCaves'):
        (runtime/f'Launch{scene}.cmd').write_text(fr"""@echo off
setlocal
cd /d "%~dp0"
set "ISOLITH_ASSET_MAP=%CD%\assets.tsv"
set "LOCALAPPDATA=%CD%\private"
set "APPDATA=%CD%\private"
set "TMP=%CD%\private"
set "TEMP=%CD%\private"
if not exist private mkdir private
EditorApp.exe --backend dx12 --scene assets/scenes/{scene}.scene %*
""")
        for name,enabled in (('Wave84',True),('Control',False)):
            settings = dict(PROFILE='integrated',VG_ALLOCATOR=2,MESH_MIB=512,VERTEX_BYTES=24,
                            CULL=7,PROBE_LOOKUP=1,CAPTURE_REUSE=3,NEAR_FIRST=1,
                            W6_COALESCE=1,W6_FILTER=1)
            if not enabled:
                for option in ('CULL','PROBE_LOOKUP','CAPTURE_REUSE','NEAR_FIRST','W6_COALESCE','W6_FILTER'):
                    settings[option]=0
            if scene=='MountainCaves':
                settings['CAMERA_LIGHT']=1
            switches=''.join(f'set "ISOLITH_{k}={v}"\n' for k,v in settings.items())
            (runtime/f'{name}{scene}.cmd').write_text(
                '@echo off\nsetlocal\n'+switches+f'"%~dp0Launch{scene}.cmd" %*\n')
    print(len(inputs),'verified inputs',len(set(i['oid'] for i in inputs.values())),'distinct objects',runtime)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime',type=Path,default=Path('out/dev/src/editor'))
    prepare(parser.parse_args().runtime.resolve())

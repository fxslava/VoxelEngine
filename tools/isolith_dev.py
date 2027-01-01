"""Resolve a checkout's committed inputs. No smudge, downloads, links or scene copies."""
import argparse
import shutil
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
            # A sparse or independent clone can have no primary copy.
            # Publish the pinned document once, keeping the runtime writable.
            if not path.is_file() or git('-C',str(primary),'hash-object','--path='+name,name).decode().strip()!=blob:
                common = Path(git('rev-parse','--path-format=absolute','--git-common-dir').decode().strip())
                cache=common/'isolith-inputs'/blob
                cache.mkdir(parents=True, exist_ok=True)
                path=cache/Path(name).name
                if not path.exists():
                    import tempfile
                    with tempfile.NamedTemporaryFile(dir=cache,delete=False) as tmp:
                        tmp.write(data)
                    try:
                        os.rename(tmp.name,path)
                    except FileExistsError:
                        os.unlink(tmp.name)
                if path.read_bytes()!=data:
                    raise ValueError(f'Corrupt Git input {blob} for {name}')
        inputs[name] = dict(source=str(path),oid=oid)
    return inputs


def prepare(runtime):
    inputs = resolve(runtime)
    runtime.mkdir(parents=True,exist_ok=True)
    (runtime/'assets/scenes').mkdir(parents=True,exist_ok=True)
    (runtime/'assets.tsv').write_text(''.join(f"{key}\t{item['source']}\n" for key,item in inputs.items()),encoding='utf8')
    (runtime/'inputs.json').write_text(json.dumps(dict(commit=git('rev-parse','HEAD').decode().strip(),
                                                      assets=inputs),indent=2))
    # The baker enumerates and edits these files. Never point it at LFS.
    for name,item in inputs.items():
        if name.startswith('assets/distributions/') and name.endswith('.isodist'):
            dest=runtime/name
            dest.parent.mkdir(exist_ok=True,parents=True)
            if not dest.exists():
                with open(item['source'],'rb') as src, dest.open('xb') as dst:
                    shutil.copyfileobj(src,dst)
    for scene in ('Canyon','MountainCaves','Mountain'):
        camera=' --initial-camera -105.47 32.24 17 .22 3' if scene=='Mountain' else ''
        settings='set ISOLITH_QUALITY=2\nset ISOLITH_CAMERA_LIGHT=0\nset ISOLITH_PROFILE=integrated\nset ISOLITH_VG_ALLOCATOR=2\nset ISOLITH_GEO_DIRECT=1\n' if scene=='Mountain' else ''
        if scene=='Mountain':
            # A fixture request is distinct from the saved visibility switch.
            # Explicit controls, benchmark launchers and author choices win.
            settings += r"""if not defined ISOLITH_COATING (
  set "ISOLITH_COATING=1"
  if not defined ISOLITH_COATING_GRAPH if exist "assets\materials\MountainLOD.isograph" if exist "assets\materials\FullMountain.bin" (
    set "ISOLITH_COATING_GRAPH=assets/materials/MountainLOD.isograph"
    set "ISOLITH_FULL_MOUNTAIN=assets/materials/FullMountain.bin"
  )
)
"""
        (runtime/f'Launch{scene}.cmd').write_text(fr"""@echo off
setlocal
cd /d "%~dp0"
set "ISOLITH_ASSET_MAP=%CD%\assets.tsv"
set "LOCALAPPDATA=%CD%\private"
set "APPDATA=%CD%\private"
set "TMP=%CD%\private"
set "TEMP=%CD%\private"
if not exist private mkdir private
{settings}EditorApp.exe --backend dx12 --scene assets/scenes/{scene}.scene{camera} %*
""")
        for name,enabled in (('Wave84',True),('Control',False)):
            settings = dict(PROFILE='integrated',VG_ALLOCATOR=2,MESH_MIB=512,VERTEX_BYTES=24,
                            CULL=7,PROBE_LOOKUP=1,CAPTURE_REUSE=3,NEAR_FIRST=1,
                            W6_COALESCE=1,W6_FILTER=1)
            if not enabled:
                for option in ('CULL','PROBE_LOOKUP','CAPTURE_REUSE','NEAR_FIRST','W6_COALESCE','W6_FILTER'):
                    settings[option]=0
            if scene=='Mountain':
                settings['COATING']=0
            if scene=='MountainCaves':
                settings['CAMERA_LIGHT']=1
            switches=''.join(f'set "ISOLITH_{k}={v}"\n' for k,v in settings.items())
            (runtime/f'{name}{scene}.cmd').write_text(
                '@echo off\nsetlocal\n'+switches+f'"%~dp0Launch{scene}.cmd" %*\n')
    (runtime/'LaunchBaker.cmd').write_text('@echo off\nsetlocal\nset "ISOLITH_COATING=0"\nset "ISOLITH_INSPECT_ASSET=dist://FloweringGrass"\ncall "%~dp0LaunchMountain.cmd" %*\n',encoding='ascii')
    for demo in ("MaterialGraph","HybridMountain","Excavation"):
        shell = shutil.which("pwsh") or "pwsh"
        launcher = Path(__file__).resolve().with_name("w17_launch.ps1")
        (runtime / f"Launch{demo}.cmd").write_text(
            f'@echo off\n"{shell}" -NoProfile -File "{launcher}" -Demo {demo}\n', encoding="utf8")
    from w19_package import launchers
    launchers(runtime)
    from w17_vegetation import install
    install(runtime)
    print(len(inputs),'verified inputs',len(set(i['oid'] for i in inputs.values())),'distinct objects',runtime)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime',type=Path,default=Path('out/dev/src/editor'))
    prepare(parser.parse_args().runtime.resolve())

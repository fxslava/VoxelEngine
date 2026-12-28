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


def resolve():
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
            if not path.is_file() or git('-C',str(primary),'hash-object','--path='+name,name).decode().strip()!=blob:
                raise ValueError(f'Primary asset differs from HEAD: {name} ({blob})')
        inputs[name] = dict(source=str(path),oid=oid)
    return inputs


def prepare(runtime):
    inputs = resolve()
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
    print(len(inputs),'verified inputs',len(set(i['oid'] for i in inputs.values())),'distinct objects',runtime)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime',type=Path,default=Path('out/dev/src/editor'))
    prepare(parser.parse_args().runtime.resolve())

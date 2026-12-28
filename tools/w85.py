"""Wave 8.5 Development launchers and locked MountainCaves replays."""
import json, subprocess
from pathlib import Path
from isolith_dev import resolve

root=Path(__file__).resolve().parents[1]
slot=root.parent
scene='assets/scenes/MountainCaves.scene'
arms={'A':('dx','DX12','Control'),'B':('dx','DX12','Optimized'),
      'C':('cu','CUDA','Control'),'D':('cu','CUDA','Optimized')}
initial=[468,32,-349,.80,30]

def settings(k):
    backend,label,mode=arms[k]
    on=int(mode=='Optimized')
    flags=dict(HIDE_GRID=1,CONTACT='adaptive',PROFILE='authored',PRESET=9,QUALITY=2,CAMERA_LIGHT=1,RENDER_PERCENT=100,
               SHADOW_PLANE=on,PROBE_LOOKUP=on,W6_COALESCE=on,W6_FILTER=on)
    if backend=='dx':
        flags.update(VG_ALLOCATOR=2*on,VERTEX_BYTES=24 if on else 60,MESH_MIB=1024,
                     VERTEX_EQUAL_DETAIL=1,CULL=7*on,NEAR_FIRST=on,CAPTURE_REUSE=3*on)
        if on:
            flags.update(COPY_WORDS=1,BRUSH_BATCH=8)
    return {f'ISOLITH_{key}':str(v) for key,v in flags.items()}

def binary(k):
    backend,label,_=arms[k]
    return root/'out'/backend/'src/editor'/('EditorDx12.exe' if backend=='dx' else 'EditorCuda.exe')

def prepare(home,inputs):
    (home/'assets/scenes').mkdir(parents=True,exist_ok=True)
    (home/'private').mkdir(exist_ok=True)
    (home/'assets.tsv').write_text(''.join(f"{key}\t{v['source']}\n" for key,v in inputs.items()),encoding='utf8')

def launchers(inputs):
    dest=slot/'Launch'
    for k,(_,label,mode) in arms.items():
        name=f'MountainCaves {label} {mode}'
        home=dest/k
        prepare(home,inputs)
        cmd=['@echo off','setlocal','cd /d "%~dp0'+k+'"',
             'for /f "tokens=1 delims==" %%v in (\'set ISOLITH_ 2^>nul\') do set "%%v="',
             'set "ISOLITH_ASSET_MAP=%CD%\\assets.tsv"']
        cmd += [f'set "{key}=%CD%\\private"' for key in ('APPDATA','LOCALAPPDATA','TMP','TEMP')]
        cmd += [f'set "{key}={v}"' for key,v in settings(k).items()]
        cmd += [f'"{binary(k)}" --scene {scene} --initial-camera '+' '.join(map(str,initial))+' %*']
        (dest/(name+'.cmd')).write_text('\n'.join(cmd)+'\n')
    print(dest)

if __name__=='__main__':
    inputs=resolve()
    reports=slot/'reports'
    reports.mkdir(exist_ok=True)
    manifest=reports/'inputs.json'
    if manifest.exists():
        if json.loads(manifest.read_text())['assets']!=inputs:
            raise RuntimeError('Existing evidence uses different assets. Preserve it in its original lease.')
    else:
        head=subprocess.check_output(['git','rev-parse','HEAD']).decode().strip()
        manifest.write_text(json.dumps(dict(commit=head,assets=inputs),indent=2))
    launchers(inputs)

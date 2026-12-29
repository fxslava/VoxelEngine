"""Generate private Wave 12.1 launchers alongside a verified integration."""
import hashlib
import json
from pathlib import Path
import subprocess
from w12_gallery import poses


def main():
    checkout=Path.cwd()
    root=checkout.parent
    runtime=checkout/'out/dev/src/editor'
    seed=root/'reports/fields/granite/Mountain.vvf'
    inputs=json.loads((runtime/'inputs.json').read_text())
    if checkout.name!='integration' or inputs['commit']!=subprocess.check_output(
            ['git','rev-parse','HEAD'],text=True).strip():
        raise ValueError('Resolve the leased integration at HEAD first')
    with seed.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!='c0fee63fbfcf06e9cc57838d3f9ae55059436718c1a8a7bf52c3b19d31e3fc0b':
            raise ValueError('Expected Wave 12 Mountain seed')
    recipe=dict(PRESET=9,QUALITY=2,CAMERA_LIGHT=1,EV=0,GRASS_MODE=0,MATERIALS=1,
        MATERIAL_CHUNK=4,MATERIAL_WIDE=1,INDIRECTION_MIB=64,GEO_AUTOMATIC=1,
        GEO_LOD_BIAS=0,GEO_ENABLE=1,GEO_EVAL=1,GEO_GRANITE=1,GEO_PRESET=0,GEO_TILING=8,
        GEO_OCTAVES=20,GEO_DENSITY=170,GEO_AO_QUALITY=1,GEO_NORMALS=1,GEO_RETAIN=1)
    for scene,views in poses.items():
        for label,target,view,budget,moving in [('Open',.5,0,2048,1024),('Inspect',1,0,4096,2048),
                                                ('Regions',.5,30,2048,1024)]:
            pose=' '.join(map(str,views[0] if not view else [0,2750,-3,1.5697,2500]))
            settings=dict(recipe,MATERIAL_POOL_MIB=512 if target==1 else 256,
                          MATERIAL_FEEDBACK_SHIFT=3 if target==1 else 2,GEO_REFINEMENT=5 if target==1 else 3,
                          GEO_TEXELS=target,GEO_BATCH=budget,GEO_MOVING_BATCH=moving,MATERIAL_VIEW=view)
            switches=''.join(f'set "ISOLITH_{k}={v}"\n' for k,v in settings.items())
            cmd=fr"""@echo off
setlocal
cd /d "%~dp0integration\out\dev\src\editor" || exit /b 2
set "ISOLITH_ASSET_MAP=%CD%\assets.tsv"
set "ISOLITH_GEO_FIELDS=%~dp0reports\fields\granite\Mountain.vvf"
set "LOCALAPPDATA=%CD%\private"
set "APPDATA=%CD%\private"
set "TMP=%~dp0tmp"
set "TEMP=%~dp0tmp"
if not exist private mkdir private
if not exist "%ISOLITH_GEO_FIELDS%" exit /b 3
if not exist "%ISOLITH_ASSET_MAP%" exit /b 4
{switches}EditorApp.exe --backend dx12 --scene assets/scenes/{scene}.scene --initial-camera {pose} %*
exit /b %errorlevel%
"""
            (root/f'{label}{scene}.cmd').write_text(cmd,encoding='ascii')


if __name__=='__main__':
    main()

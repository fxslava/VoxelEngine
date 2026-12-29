"""Generate review-only relative launchers from a resolved slot integration."""
import json
import subprocess
from pathlib import Path
from w12_gallery import poses

def main():
    integration=Path.cwd()
    root=integration.parent
    runtime=integration/'out/dev/src/editor'
    if integration.name!='integration' or not (root/'reports/fields/granite/Mountain.vvf').is_file():
        raise ValueError('Run from the leased integration with a prepared Mountain seed')
    commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    if json.loads((runtime/'inputs.json').read_text())['commit']!=commit:
        raise ValueError('Resolve the current commit with tools/isolith_dev.py')
    for scene,views in poses.items():
        for label,scale,refine,density in [('Open',8,0,170),('Inspect',8,2,280),('Reference',1,0,170)]:
            settings=dict(PRESET=9,QUALITY=2,CAMERA_LIGHT=1,EV=0,GRASS_MODE=0,MATERIALS=1,
                          MATERIAL_POOL_MIB=256,MATERIAL_FEEDBACK_SHIFT=int(density>170),GEO_ENABLE=1,GEO_EVAL=1,GEO_GRANITE=1,
                          GEO_TILING=scale,GEO_BATCH=2048,GEO_OCTAVES=20,
                          GEO_DENSITY=density,GEO_REFINEMENT=refine)
            pose=' '.join(map(str,views[0]))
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
            path=root/f'{label}{scene}.cmd'
            path.write_text(cmd,encoding='ascii')
            print(path)

if __name__=='__main__':
    main()

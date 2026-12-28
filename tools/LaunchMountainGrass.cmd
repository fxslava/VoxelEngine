@echo off
setlocal
cd /d "%~dp0..\out\dev\src\editor" || exit /b 1
set "ISOLITH_ASSET_MAP=%CD%\assets.tsv"
set "LOCALAPPDATA=%CD%\private"
set "APPDATA=%CD%\private"
set "TEMP=%CD%\private"
set "TMP=%CD%\private"
if not exist private mkdir private
if not defined ISOLITH_VSYNC set "ISOLITH_VSYNC=0"
set "ISOLITH_PRESET=9"
set "ISOLITH_QUALITY=2"
set "ISOLITH_CAMERA_LIGHT=1"
set "ISOLITH_EV=0"
set "ISOLITH_MASK_MODE=0"
if not defined ISOLITH_GRASS_MODE set "ISOLITH_GRASS_MODE=3"
if not defined ISOLITH_GRASS_REAL set "ISOLITH_GRASS_REAL=1"
if not exist Mountain.grass.f32 exit /b 2
EditorApp.exe --scene assets/scenes/Mountain.scene --initial-camera -105.47 32.24 17 .22 3 --show-sculpt %* --backend dx12
exit /b %errorlevel%

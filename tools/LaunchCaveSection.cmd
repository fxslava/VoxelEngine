@echo off
setlocal
cd /d "%~dp0..\out\dev\src\editor" || exit /b 1
set "ISOLITH_ASSET_MAP=%CD%\assets.tsv"
set "LOCALAPPDATA=%CD%\private"
set "APPDATA=%CD%\private"
set "TEMP=%CD%\private"
set "TMP=%CD%\private"
if not exist private mkdir private
set "ISOLITH_PRESET=9"
set "ISOLITH_QUALITY=2"
set "ISOLITH_CAMERA_LIGHT=1"
set "ISOLITH_EV=0"
set "ISOLITH_FIELDS_PANEL=1"
EditorApp.exe --scene assets/scenes/MountainCaves.scene --initial-camera 468 32 -349 .80 30 --backend dx12 %*
exit /b %errorlevel%

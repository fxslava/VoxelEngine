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
if not defined ISOLITH_MOUNTAIN_FIELDS set "ISOLITH_MOUNTAIN_FIELDS=section"
EditorApp.exe --scene assets/scenes/Mountain.scene --initial-camera -105.47 34 8 .55 12 --backend dx12 %*
exit /b %errorlevel%

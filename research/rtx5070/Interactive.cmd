@echo off
setlocal
set "scene=Mountain"
if /I "%~2"=="MountainCaves" set "scene=MountainCaves"
set "fields=%~dp0..\uhd630\fields\granite\Mountain.vvf"
set "variant=%~1"
if /I "%~3"=="flight" set "variant=Adaptive-%~1"
if /I "%~3"=="adaptive" set "variant=Adaptive-%~1"
cd /d "%~dp0..\..\..\reports\rtx5070\interactive\%variant%" || exit /b 2
if not exist EditorDx12.exe exit /b 2
if not exist assets.tsv exit /b 2
if not exist "%fields%" exit /b 2
if not exist private mkdir private
for /f "tokens=1 delims==" %%v in ('set ISOLITH_ 2^>nul') do set "%%v="
set "APPDATA=%CD%\private"
set "LOCALAPPDATA=%CD%\private"
set "TMP=%CD%\private"
set "TEMP=%CD%\private"
set "ISOLITH_ASSET_MAP=%CD%\assets.tsv"
set "ISOLITH_GEO_FIELDS=%fields%"
set ISOLITH_PRESET=9
set ISOLITH_QUALITY=2
set ISOLITH_CAMERA_LIGHT=1
set ISOLITH_VSYNC=0
set ISOLITH_GRASS_MODE=0
set ISOLITH_EV=0
set ISOLITH_MATERIALS=1
set "ISOLITH_GEO_GENERATOR=%~1"
set ISOLITH_GEO_GPU=0
set ISOLITH_GEO_ENABLE=1
set ISOLITH_GEO_GRANITE=1
set ISOLITH_GEO_EVAL=1
set ISOLITH_GEO_BATCH=4096
set ISOLITH_GEO_RETAIN=1
set ISOLITH_GEO_TILING=8
set ISOLITH_GEO_OCTAVES=20
set ISOLITH_GEO_AUTOMATIC=1
set ISOLITH_GEO_REFINEMENT=5
set ISOLITH_GEO_TEXELS=1
set ISOLITH_GEO_LOD_BIAS=0
set ISOLITH_MATERIAL_POOL_MIB=512
set ISOLITH_MATERIAL_CHUNK=4
set ISOLITH_INDIRECTION_MIB=64
set ISOLITH_MATERIAL_FEEDBACK_SHIFT=3
set ISOLITH_MATERIAL_WIDE=1
if /I "%~3"=="adaptive" (
    set "ISOLITH_GEO_GPU=1"
    set "ISOLITH_GEO_STRATEGY=MotionAdaptive"
    set "ISOLITH_GEO_REDUCTION=8"
    set "ISOLITH_GEO_BUDGET_US=600"
    set "ISOLITH_GEO_POLICY_FILE=%~dp0AdaptiveSettings.txt"
)
if /I "%~3"=="flight" (
    set "ISOLITH_GEO_GPU=1"
    set "ISOLITH_GEO_STRATEGY=MotionAdaptive"
    set "ISOLITH_GEO_REDUCTION=8"
    set "ISOLITH_GEO_BUDGET_US=600"
    set "ISOLITH_GEO_AGGREGATE=1"
    set "ISOLITH_GEO_REFINEMENT=3"
    set "ISOLITH_GEO_TEXELS=0.5"
    set "ISOLITH_GEO_POLICY_FILE=%~dp0FlightSettings.txt"
)
EditorApp.exe --backend dx12 --scene assets/scenes/%scene%.scene --initial-camera 0 69.94 -30 0.30 6
exit /b %errorlevel%

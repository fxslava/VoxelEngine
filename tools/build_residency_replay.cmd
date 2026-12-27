@echo off
rem Run in an x64 Visual Studio developer shell. Dependencies come from a configured build.
setlocal
if "%~2"=="" (
  echo Usage: build_residency_replay.cmd path-to-_deps output-directory
  exit /b 2
)
if not exist "%~2" mkdir "%~2" || exit /b 1
set "root=%~dp0.."
set "deps=%~f1"
pushd "%~2" || exit /b 1
cl /nologo /std:c++20 /EHsc /O2 /bigobj /DNOMINMAX /DVOXEL_DX12_ONLY /D_CRT_SECURE_NO_WARNINGS ^
 /I"%root%\src" /I"%deps%\entt-src\src" /I"%deps%\json-src\include" ^
 "%root%\tests\residency_replay.cpp" "%root%\src\compute\svo\virtualGeometryFrame.cpp" /Fe:residency_replay.exe
set "result=%errorlevel%"
popd
exit /b %result%

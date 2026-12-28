@echo off
setlocal
if not exist "%~dp0..\out\dev\src\editor\valley\path.json" exit /b 2
call "%~dp0LaunchMountainGrass.cmd" --initial-camera -105.47 39 9 .46 12 --terrain-script valley\path.json %*
exit /b %errorlevel%

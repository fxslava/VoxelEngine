@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "source=assets"
if exist "config\isolith.version" set "source=seed\assets"
set "target=%~1"
if not defined target set "target=%USERPROFILE%\Documents\ISOLITH\MountainCaves-%RANDOM%-%RANDOM%"
if exist "%target%" exit /b 2
if not exist "%source%\scenes\MountainCaves.scene" exit /b 3
mkdir "%target%" || exit /b 4
robocopy "%source%" "%target%\assets" /E /XJ /R:1 /W:1 /COPY:DT /NFL /NDL /NP
if errorlevel 8 exit /b 5
echo Project created in "%target%\assets\scenes"
exit /b 0

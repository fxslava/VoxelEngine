@echo off
setlocal
set "shell=pwsh.exe"
if exist "%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\native\powershell\pwsh.exe" set "shell=%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\native\powershell\pwsh.exe"
"%shell%" -NoProfile -File "%~dp0demo.ps1" -Choice 4
if errorlevel 1 (
    echo Visual playback stopped.
    pause
    exit /b 1
)

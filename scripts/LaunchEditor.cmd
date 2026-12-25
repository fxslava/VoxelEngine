@echo off
setlocal
cd /d "%~dp0" || exit /b 1
rem This package contains the native DX12 entry point only.
set "DX12_EDITOR=%~dp0VoxelEditor.exe"
set "PATH=%~dp0;%SystemRoot%\System32;%SystemRoot%"
set "CUDA_PATH="
set "CUDA_HOME="
"%DX12_EDITOR%" --scene "assets\scenes\Foundry.scene" %*
exit /b %errorlevel%

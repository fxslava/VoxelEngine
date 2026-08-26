@echo off
REM Test-only build wrapper. Same vcvars requirement as build_release.bat; the
REM deploy_ptx/deploy_hlsl targets are NOT optional (see build_release.bat).
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" || exit /b 1
cmake --preset release || exit /b 1
cmake --build out/build/release --target CudaAlgoTests deploy_ptx_CudaAlgoTests deploy_hlsl_CudaAlgoTests || exit /b 1

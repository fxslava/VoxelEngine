@echo off
REM Shift-12 build wrapper. The shell has no MSVC environment (SESSION_HANDOFF §5),
REM and inline `cmd /c "...vcvars64.bat" && cmake` from Git Bash gets its quoting
REM mangled -- hence a .bat.
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" || exit /b 1
cmake --preset release || exit /b 1

REM ---------------------------------------------------------------------------
REM THE deploy_ptx_* TARGETS ARE NOT OPTIONAL, AND NAMING THE EXECUTABLES IS NOT
REM ENOUGH TO GET THEM.
REM
REM PostBuild.cmake deploys compiled PTX through a dedicated always-run target
REM rather than a POST_BUILD step, because editing a kernel relinks nothing and a
REM POST_BUILD copy would therefore never fire (its comment explains this at
REM length). Those targets are in ALL -- but `--target CudaAlgoTests EditorApp`
REM does not build ALL, so this wrapper skipped them and reintroduced exactly the
REM staleness the CMake was written to prevent.
REM
REM Observed in shift 13: the intermediate PTX was two minutes old, the deployed
REM copy was a day old, and CudaAlgoTests faulted inside the driver because it
REM launched a kernel whose signature had gained two arguments in source only.
REM The symptom is an access violation with no stack in the test body, which
REM points nowhere near the build.
REM ---------------------------------------------------------------------------
cmake --build out/build/release --target CudaAlgoTests EditorApp deploy_ptx_CudaAlgoTests deploy_ptx_EditorApp deploy_ptx_DX12App deploy_hlsl_CudaAlgoTests deploy_hlsl_EditorApp || exit /b 1

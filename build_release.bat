@echo off
REM Shift-12 build wrapper. The shell has no MSVC environment (SESSION_HANDOFF §5),
REM and inline `cmd /c "...vcvars64.bat" && cmake` from Git Bash gets its quoting
REM mangled -- hence a .bat.
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" || exit /b 1
cmake --preset release || exit /b 1

REM VoxelRelease includes the editor and tests plus runtime HLSL and, when enabled, PTX deployment.
cmake --build out/build/release --target VoxelRelease || exit /b 1

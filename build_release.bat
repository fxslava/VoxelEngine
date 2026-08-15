@echo off
REM Shift-12 build wrapper. The shell has no MSVC environment (SESSION_HANDOFF §5),
REM and inline `cmd /c "...vcvars64.bat" && cmake` from Git Bash gets its quoting
REM mangled -- hence a .bat.
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" || exit /b 1
cmake --preset release || exit /b 1
cmake --build out/build/release --target CudaAlgoTests EditorApp || exit /b 1

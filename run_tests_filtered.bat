@echo off
REM Same wrapper as run_tests.bat, but with a -R regex passed through as %1.
REM Kept beside it rather than folded into it: the correctness preset with no
REM filter is what the shift's "zero regressions" claim is made against, and a
REM wrapper that took an argument would make it easy to think a filtered run was
REM the whole suite.
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" || exit /b 1
ctest --test-dir out/build/release --preset correctness --output-on-failure -R "%~1"

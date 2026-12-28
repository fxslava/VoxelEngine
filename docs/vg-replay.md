# Reproducing Wave 8.2.1

Use PowerShell 7.3 or later and the held ISOLITH slot. Keep artifacts, fixtures and package copies under the lease. The commands below assume an initialized VS 2026 x64 developer shell, Windows SDK, Ninja, CMake, Git LFS and Python 3.12 with Pillow, NumPy and Markdown. Use the same compiler, pinned scene collection and profile for both sides.

Use distinct checkouts at c63e081 (instrumented reference) and the published feature revision. For each, from its project directory, point $pkg to a fresh writable slot-local directory. Use the final checkout for the harness and reporting tools on both sides. The previous a354359 release uses legacy tracing only.

~~~powershell
cmake -S . -B out/w4-dx -G Ninja -DCMAKE_BUILD_TYPE=Release -DVOXEL_ENABLE_CUDA=OFF
cmake --build out/w4-dx --parallel 4 --target EditorApp NativeVoxelTests
python -B tools/package_integrated.py assemble $pkg
~~~

For the tests use the feature checkout, the original session ID, and package paths ending in DX12. Never benchmark a published directory in place. The example uses the secondary machine's slot location.

~~~powershell
$slot='S01'
$sid='w82-01a2bc26'
$lease='C:\ISOLITH\Slots\S01'
$env:TEMP=$env:TMP="$lease\tmp"
$root=Join-Path $lease ('reports\repeat821-'+[guid]::NewGuid())
$report=Join-Path $root 'Review'
$env:PYTHONPATH="$lease\py;$lease\integration\tools"
./tools/isolith_slot.ps1 status
./tools/vg821_suite.ps1 -Slot $slot -Session $sid -Package $baseline -OutputRoot $root -Side before
python -B tools/vg821_first.py $root
./tools/vg821_suite.ps1 -Slot $slot -Session $sid -Package $candidate -OutputRoot $root -Side final
python -B tools/vg821_collect.py $root $report before
python -B tools/vg821_collect.py $root $report final
python -B tools/vg821_collect.py $root $report assets
Copy-Item docs/vg-replay.md "$report/Reproduce.md"
python -B tools/vg821_report.py $report
python -B tools/vg821_verify.py $report
~~~

Each run records the executable hash, revision, invocation, environment overrides and timings. Use a fresh output directory for each independent run. The suite takes the shared device lock and launches one editor at a time. Individual runs from the suite can also be executed inside a single benchmark block. Use the same writable package setup and keep hardware experiments serialized.

~~~powershell
./tools/isolith_slot.ps1 benchmark -Slot $slot -Session $sid -Run {
    python -B tools/vg821_run.py $candidate "$root/manual" full Height --shots
    python -B tools/vg821_run.py $candidate "$root/limits" full CaveClay --set BRUSH_BATCH 1
    python -B tools/vg821_run.py $candidate "$root/validate" off Cave --set BRUSH_BATCH 8 --set VALIDATE_BRUSHES 1
}
python -B -m unittest tools/test_vg821_path.py tools/test_analyze_sculpt_families.py
./out/w4-dx/NativeVoxelTests.exe '--gtest_filter=TerrainHeightTest.*:VirtualVoxelStroke.*:TerrainSmooth.*:VistaPriority.*:VirtualGeometry*.*:Dx12Residency.*:AdaptiveResidency.*:VistaTest.*:VistaTerrain.*'
~~~

The phase comparison uses frame 55 as the first live input. The first 45 frames include cold scheduling and admission, but exclude process and shader startup before the geometry tick. Process lifetime is in run.json. CaveClay includes edits, Smooth and history actions. CaveFlight takes a collision-bypassing scripted path that reaches a wall. CaveTransit uses half the translation. Flight, Flight128 and Flight256 use identical Canyon waypoints and return at frames 145–185. Empty adds a procedural sphere at frame 62, then voxel addition and subtraction at frames 99 and 127. The finite end windows do not prove long-term cache behavior.

For an additional coverage patch, use a fresh sibling suite named patch and pass --patch patch to the final collector. It selects every complete route from that suite and leaves untouched routes on the previous build. All source versions are listed under Evidence. The original replay is in failure, with the instrumented repeats in after-failure, final-failure and patch-failure. For a fresh two-build comparison the baseline capture is in before-failure.

Keep Timeline.html next to paths, and shadows.html next to the shadow folders. All gallery PNGs are engine output. Source links in the architecture notes resolve from docs in the checkout. The profiling directory retains raw event, page table, shader tick, raster and console logs. The report includes full operation tables, raw compute clocks, compressed page histories, selected family histories, stage timing, summary tables and exact regeneration commands.

# Validation, profiling and release

Start with the smallest check that exercises the changed boundary. Select the backend, build configuration, scene and input revision before interpreting any result. [Application entry points](../systems/application.md) explains the launcher and native and CUDA targets.

## Build and run the test suites

Use the managed build callback in the ISOLITH workspace skill. Resolve mapped inputs and use a private CMake directory. Use x64 MSVC, Windows SDK/DXC, CMake and Ninja. Match cached vendor revisions to [cmake/Dependencies.cmake](../../cmake/Dependencies.cmake). Native builds use `VOXEL_ENABLE_CUDA=OFF`; use `ON` for a build that must have CUDA. The checked-in [tools/isolith_build.ps1](../../tools/isolith_build.ps1) is an older native helper that writes `out/dev`; the host-managed equivalent uses slot-specific output paths. [CMakePresets.json](../../CMakePresets.json) describes Ninja Debug, Release and Retail and the Visual Studio generator. The Release preset enables profiling. Retail disables it.

After configuring with CUDA off, inside the slot build callback:

```powershell
cmake --build $env:ISOLITH_BUILD_DIR --target NativeVoxelTests TerrainPhysicsTests TerrainEditingTests EditorShortcutTests GraphTests
ctest --test-dir $env:ISOLITH_BUILD_DIR --output-on-failure -R '^(NativeVoxelContracts|TerrainPhysics|TerrainEditing|EditorShortcuts|GraphTests)$'
```

For GPU validation run the corresponding device checks under the managed benchmark callback using the configured build directory. Use `ctest --test-dir $env:ISOLITH_BUILD_DIR -N` to enumerate registered checks. Registration and compilation are separate. A test target name can differ from the CTest selector.

| Check | Source and applicability |
| --- | --- |
| `NativeVoxelTests` → `NativeVoxelContracts` | [cmake/NativeDX12.cmake](../../cmake/NativeDX12.cmake) registers common native and backend-neutral contract coverage. It includes backend selection, config, residency planning, scenes and frame sync. |
| `TerrainPhysicsTests`, `TerrainEditingTests`, `ProbeSchedulerTests`, `SplineSweepTests`, `EditorShortcutTests` | [CMakeLists.txt](../../CMakeLists.txt) registers these outside the CUDA gate. Some test targets compile the production implementation directly. |
| `MeshGpuTests` → `NativeMeshGPU`; `NativeDensityTest` → `NativeDensity` | [tests/dxcompute/meshGpu.cpp](../../tests/dxcompute/meshGpu.cpp) and [tests/test_dx12_density.cpp](../../tests/test_dx12_density.cpp) each own a `main` and create a D3D12 device. CTest treats return code 77 as skipped. |
| `CudaAlgoTests` → `CudaAlgorithms` and named focused filters | Use a CUDA-enabled build. For the broad correctness run, set `GTEST_FILTER=-*Benchmark*` in the process environment and run `ctest --test-dir $env:ISOLITH_BUILD_DIR -R '^CudaAlgorithms$' --output-on-failure`. [tests/suites/cuda_algo_tests.cpp](../../tests/suites/cuda_algo_tests.cpp) has the CUDA fixture and skip path. Read [tests/reference](../../tests/reference) for CPU codec comparisons. |
| `GraphTests` and opt-in native graph acceptance | [tests/graphTests.cpp](../../tests/graphTests.cpp) owns the graph unit binary. Run `python -B tools/graph_acceptance.py --runtime <runtime>` for live transitions. [tools/graph_acceptance.py](../../tools/graph_acceptance.py) uses `Driver::qualify` to exercise the editor through native MCP and wait for matching frames. |

The checked-in `tests` build preset builds the `VoxelTests` aggregate. It builds a subset of the registered suites and requires a separate CTest invocation. Use explicit targets for any other selected CTest registrations. The hosted [CI workflow](../../.github/workflows/ci.yml) installs CUDA tooling for a Release build and enforces a warning check. Its self-hosted GPU job is disabled. The hosted summary's zero detected skips falls through to a real-device claim, so use actual device identity and executed test results as evidence of GPU coverage.

## Editor replay and diagnostics

Use a private working directory and verified inputs. For a manually pinned smoke command, use the staged launcher (it supplies the resolved asset map), or launch `EditorApp.exe --backend dx12 --scene <scene> --headless-size 1920 1080 --exit-after-frame 240 --capture-dir <output>` with the map and profile set for that runtime. First check that frames reach the requested scene and backend and submit visible work. The native status line, frame counters and captured output provide independent checks. [src/editor/main.cpp](../../src/editor/main.cpp) owns `parseCommandLine`; [src/editor/headlessRoute.h](../../src/editor/headlessRoute.h) owns `route::apply` for the default headless route; [src/editor/editorApp.cpp](../../src/editor/editorApp.cpp) contains `applyHeadlessCamera`, `dumpProfileReport` and replay dispatch in `run`.

| Question | Evidence to collect |
| --- | --- |
| When did startup or submission fail? | Read `logs/engine.log`, then native `logs/dx12-errors.log`. [src/dxcompute/main.cpp](../../src/dxcompute/main.cpp) sets up optional `--debug-layer`, `--gpu-validation` and `--dred`; it enables the bounded diagnostic session log with the debug layer or DRED. Use diagnostic runs separately from performance data. |
| Which CPU/GPU lane stalls? | Use the [Profiler](../../src/core/profiler.h) (`beginFrame`, `submitEvent`, `writeReport`) and [ProfilerPanel](../../src/editor/panels/profilerPanel.cpp) (`draw`) or pass `--profile-dump <path>`. Queries can arrive after their original frame and are rejected if its slot was recycled. [Profiler tests](../../tests/suites/test_profiler.cpp) cover late delivery and ring reuse via CUDA CTest `Profiler`. |
| Is the geometry path waiting or scheduling differently? | `ISOLITH_VG_TIMELINE=<csv>` records CPU-side spans through [src/core/vgTrace.h](../../src/core/vgTrace.h) `vgtrace::span`; [tools/w84_path.py](../../tools/w84_path.py) `reconstruct` reads compatible captures. Check the current lanes and inputs before applying thresholds from past waves. |
| Is a render resource retained or duplicated? | Use [src/core/resourceTrace.h](../../src/core/resourceTrace.h) `resourceTrace::track` / `snapshot` via `ISOLITH_RESOURCE_TRACE` and `ISOLITH_RESOURCE_FRAME`. [src/renderer/graph/renderGraph.cpp](../../src/renderer/graph/renderGraph.cpp) records graph edges. Read the actual fence and owner path to explain a lifetime. |
| Did the image regress? | Capture matched frames using the same camera, scene and settings. Inspect clipping, uncovered terrain, overflow, shader/debug errors and representative images together. Time a separate matched run without captures when measuring latency. |

Report commit, executable or build identity, adapter and driver, backend, settings, scene/input identity, camera/route, resolution, warmup boundaries and missing/skipped samples. Keep cold, converged and nonconvergent cases visible. Run adapter measurements serially under the lease benchmark lock.

## Release and package routes

| Deliverable | Entry points and check |
| --- | --- |
| Native Foundry portable editor | [scripts/build_editor.ps1](../../scripts/build_editor.ps1), [scripts/package_editor.ps1](../../scripts/package_editor.ps1) and [scripts/validate_editor.ps1](../../scripts/validate_editor.ps1) are the dedicated Foundry workflow. The validator checks runtime hashes, direct and launcher starts under a clean environment, visible results and the 38-transaction brush save. [Portable editor guide](../editor-release.md) records its layout. |
| Cinematic/stock scene staging | [tools/package_cinematic.ps1](../../tools/package_cinematic.ps1) checks a clean checkout, matching binary version, a fresh destination and both build directories before invoking the packagers. [tools/distribution.py](../../tools/distribution.py) `assemble` and `seal` define payload, launchers and receipts. The script now defaults to a verified `inputs.json` map when no input switch is passed. The older [demo setup](../demo-setup.md) describes direct scene reads; check the current script for input requirements. |
| Integrated editor archives and production smoke | [tools/package_integrated.py](../../tools/package_integrated.py) `assemble` / `archive` and [tools/publish_integrated.ps1](../../tools/publish_integrated.ps1) represent the integrated profile. [tools/qualify_release.py](../../tools/qualify_release.py) `launch` validates a specific production startup profile and frame completion, and records executable and log hashes. Its expected settings and counters are profile-specific. |
| Per-user installer | [tools/Build-Installer.ps1](../../tools/Build-Installer.ps1), [tools/ISOLITH.iss](../../tools/ISOLITH.iss) and [tools/Test-Deployment.ps1](../../tools/Test-Deployment.ps1) own Inno Setup assembly and deployment checks. Exercise install, upgrade, launch and user-data preservation for an installer change. |

For a requested portable or installed release, smoke the extracted or installed payload in a clean environment after assembly. Prove the packaged input and exact binary are used. A developer runtime can hide missing DLLs, shaders, sample data or asset dependencies. Package only when requested and use the managed lifecycle for any local publication.

# Wave 1 | Native DX12 Compute

**GO for Mountain execution and interactive navigation on the tested Intel UHD Graphics 630.** Both backend choices that select DX12 passed the same 900-frame route. **NO-GO for CUDA parity sign-off.** This machine has no CUDA compiler or NVIDIA GPU. Smooth LOD transitions, compressed layers and editor feature parity remain open.

## Reproduce from the repository root

Use an x64 Visual Studio developer shell with MSVC, Windows SDK, CMake, Ninja and Git. The first configure downloads dependencies. The release preset was tested with MSVC 19.52. Use a fresh binary directory for clean verification.

```powershell
cmake --preset release -B out/build/native -DVOXEL_ENABLE_CUDA=OFF
cmake --build out/build/native --parallel 6 --target VoxelRelease
ctest --test-dir out/build/native --output-on-failure
$app = '.\out\build\native\src\editor\EditorApp.exe'
& $app --backend dx12 --scene assets/scenes/Mountain.scene
```

The launcher's default mode is Auto. DX12 defaults to Mountain. From the exterior overview, hold the right mouse button and drag to look. Use WASD to fly, Q/E to descend or ascend, Shift to boost, the wheel to change speed and Esc to exit. Initial import requires roughly 2 GB of free storage for the generated layer plus temporary storage and GPU memory for conversion. Keep the executable directory with its DLLs and shaders, and the repository assets available.

With Windows Graphics Tools installed, close the interactive run before running the route so the processes do not share the log file.

```powershell
.\tools\validate_dx12.ps1 -Build out/build/native -Output out/validation
dumpbin /dependents $app
dumpbin /dependents .\out\build\native\src\editor\EditorDx12.exe
& $app --backend cuda --scene assets/scenes/Mountain.scene
& $app --backend dx12 --scene assets/scenes/Big.scene --debug-layer --headless-size 1280 720 --exit-after-frame 60 --capture-dir out/validation/big
```

For a dual distribution configure a separate directory. AUTO enables CUDA when CMake finds a CUDA compiler. ON requires it. The original CUDA editor runs as EditorCuda.exe. The legacy DX12App demo still needs CUDA. Prepare the Mountain sidecar once with the native importer before asking the CUDA editor to open it.

```powershell
cmake --preset release -B out/build/dual -DVOXEL_ENABLE_CUDA=AUTO
cmake --build out/build/dual --parallel 6 --target VoxelRelease
$dual = '.\out\build\dual\src\editor\EditorApp.exe'
& $dual --backend dx12 --import-mountain
& $dual --backend auto --scene assets/scenes/Mountain.scene
& $dual --backend cuda --scene assets/scenes/Mountain.scene --exit-after-frame 900
```

## Baseline and target

At 7eec908, build_release.bat stopped at CMakeLists.txt line 2 with “Failed to find nvcc”. The project required CUDA during configure, so there was no original executable to launch here. CUDA headers, driver linkage, PTX generation, CUDA device/context creation, external memory and fence imports, density and mesh dispatch were all on the original path to rendering.

TestScene::spawnMountain referenced a missing 4097-square mountain_raw.r32. The legacy Voxelizer::voxelizeHeightmap entry refuses conversion after the canvas retirement. The checkout included no Mountain scene, complete mixed scene or tracked voxel sidecars. The voxelized scene descriptors alone cannot restore their data.

[Mountain.scene](../assets/scenes/Mountain.scene) uses the existing version 1 scene format and one frozen layer. Its sources are the tracked 8193-square assets/mountain.r32, Mountain_Albedo.png and Mountain_Norm.png. The chosen world spans (-1000, -50, -1000) to (1000, 250, 1000) metres on a 128 × 20 × 128 page grid. LOD0 spacing is 2000 / (128 × 32) = 0.48828125 m on every axis. The mesh budget is 1024 MiB.

On first use, the asset normalization code maps the R32 extrema to the 300 m range. [Import](../src/shaders/importMountain.hlsl) filters the source footprint at each cascade and projects distance onto the surface normal for the two-voxel density band. Three staging packets overlap GPU generation with durable sector writes. This one-time transfer produced 58,182 RAW pages in 1,771 sectors across 11 LODs, 1,907,907,348 bytes in assets/scenes/Mountain.layers/0123456789abcdef.voxel. The generated file stays local. Existing files are reused and validated. Runtime geometry comes entirely from the 3D layer. The surface textures affect shading only. There is no live CSG edit in Mountain. Mixed CSG and stored density are exercised separately in the GPU regression.

## From startup to display

1. [EditorApp](../src/editor/backendLauncher.cpp) chooses the child process before loading backend libraries. A dual build checks EditorCuda.exe, PTX files, the System32 NVIDIA driver and CUDA device 0 against the DXGI adapter 0 LUID required by existing interop. Auto retries DX12 for missing DLLs or signalled CUDA boot failure. Forced CUDA reports unavailability with exit 3. Forced DX12 bypasses the driver probe.
2. [EditorDx12](../src/dxcompute/main.cpp) creates the engine window, graphics device, renderer and assets. It loads the serialized world, CsgTree and ordered layer headers. RAW sector containers are mapped read-only. CPU work includes occupancy indexing, CSG program compilation and staging requested bytes. HLSL computes all density samples and combines stored layers by order and UUID, including positive face, edge and corner halos.
3. [VirtualGeometryManager](../src/dxcompute/virtualGeometry.cpp) implements the native ledger and operation sink for the existing VistaManager and VirtualGeometryFrame. Phase 1 ranks missing ancestors coarse first and identifies cold childless evictions fine first. Phase 2 matches slots with a 24-page admission limit. Phase 3 applies operations to the inactive table. Phase 4 flips the working table, selects covering parents until descendants are ready, meshes and publishes the matching draw packet. All cascades share 1,536 slots. A 33³ scratch volume uses the low byte of each word. Durable pages retain the existing 32³ XZY byte layout.
4. [Mesh compute](../src/shaders/computeMesh.hlsl) counts cases, scans offsets, emits triangles, relocates survivors and produces indirect commands on the GPU. Slots are stable handles. Compaction runs even on frames without new pages. The two vertex buffers each fit 8,947,848 vertices for Mountain. Visible cross-LOD faces receive transient opposing planar caps generated from the MC table. These cover the exposed contour difference and can produce visible steps. Smooth transition cells remain open.
5. The compute queue orders UAV access and transitions output buffers for handoff. The graphics queue waits for publication, runs the engine's HybridPipeline and IndirectVoxelPass with the 60-byte vertex layout, then signals completion. Compute waits on graphics before reusing a buffer two frames later. CPU waits are bounded to reuse of frame resources, explicit captures, initialization or teardown. The 32-byte diagnostic copy is read after completion and detects overflow. Draw counts and mesh allocation stay on the GPU. Shading uses the existing G-buffer, lighting, temporal resolve and tone mapping.

The [roadmap](../ARCHITECTURE_ROADMAP.md) distinguishes shipped rules from migration goals. The shared frame, ancestor funding, stable handles, unconditional swap, durable authority and retired canvas are current constraints. The native ledger replaces CUDA page allocations for this path. It does not claim a finished spatial-hash migration, general filtered analytic CSG, smooth subchunk transitions or the future brush workflow.

## Capability and dependency matrix

| Area | Native DX12 | CUDA path and outstanding verification |
|---|---|---|
| Build and startup | OFF needs no CUDA headers, compiler, runtime, driver or PTX. MSVC runtime, D3D12, DXGI, D3DCompiler and DXC are used. | Toolkit and PTX at build time. Compatible NVIDIA driver, adapter and DLLs at runtime. Dual build untested here. |
| Density and streaming | RAW containers, read-only mapping, ordered composition, bounded CSG programs, X-derived voxel size, 11 cascades. | CUDA kernels and pager remain. Compressed sidecars require the existing codec path and are rejected by native. |
| Geometry and drawing | HLSL scan, MC, caps, unconditional compaction, ExecuteIndirect, queue fences. Capacity overflow fails explicitly. | Existing CUDA kernels, shared buffers and interop remain. GPU-to-GPU parity unverified. |
| Interaction | Engine window, editor flight camera, headless route, PNG captures and debug layer. | Full docked editor stays on CUDA. Native omits editing, picking, PageID feedback prioritization, debug views, physics, erosion and particles. |

## Validation evidence

Paths below are local build outputs. The clean build used out/deps.cmake to point FetchContent at cached dependency **sources** in out/deps. No prior binary directory or object files were reused. See out/clean.log, out/imports.txt, out/cuda.log and out/bake.log. Both executable import lists were free of CUDA dependencies. Forced CUDA exited 3 as expected.

All three CTest entries ran and passed. NativeVoxelContracts passed 254 tests across 34 suites. NativeMeshGPU matched all 256 CUDA MC lookup cases and exercised survivor-only compaction, slot replacement and six cap orientations. NativeDensity passed 14/14 GPU probes for live CSG plus RAW at two levels and all seven positive halo regions. The storage test exercises all 11 levels. See out/build/native/Testing/Temporary/LastTest.log.

The shared deterministic route ran twice at 1920 × 1080 with the debug layer on Intel UHD Graphics 630. Forced DX12 and Auto had identical logged counters, density sample hashes and byte-identical PNGs. These are repeatability checks on one backend. No CUDA images or kernel outputs were available for comparison.

| Frame | Requested | Resident | Drawn vertices | Density sample hash |
|---|---:|---:|---:|---|
| 240 | 407 | 534 | 3,478,086 | 5fe33229 |
| 540 | 432 | 571 | 3,492,258 | b5a885cd |
| 900 | 162 | 213 | 1,248,426 | 0cfc5cf5 |

- out/validation/{dx12,auto}/ contains engine.log and frame-240.png, frame-540.png and frame-900.png. See out/validation/matching-results.txt for the per-sample results and SHA-256 values.
- The unmodified first waypoint at (0, 30, -120) is underground at this location, where the surface is about 72 m high. Frame 240 exposes internal faces. The interactive camera opens at the third waypoint. The exterior views show the cliff and the full peak.
- Frame 270 showed 25 fallback parents while streaming. All logged route samples had zero uncovered requests and zero overflow. The debug log recorded no D3D12 warnings or errors. A connected-component check of the exact clear color found no enclosed areas larger than three pixels in the two exterior captures. This cannot rule out every subpixel crack or transient artifact.
- The live session ran for 2,855 frames. Camera travel changed the visible LOD mix and resident count from 213 to 529 and back to 310 at frames 1620, 1680 and 1710. See out/validation/interactive-sample.log. Big.scene also drew 4,767,588 vertices in 573 draws by frame 60 with no overflow or uncovered requests. See out/big.log and out/validation/big/frame-60.png.

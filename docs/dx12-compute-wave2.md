# Wave 2 | Procedural editing with DX12 Compute

The original docked **EditorApp** runs on Intel UHD Graphics 630 without a CUDA toolkit, driver, runtime, kernels or NVIDIA device. The native editor opens [Foundry](../assets/scenes/Foundry.scene) by default. It remains a subset of the CUDA editor. Wave 2 started on develop at 52e1f1d, the merge of [Wave 1](dx12-compute-wave1.md) at 578ae55.

## Build and run

Run from the repository root in an x64 Visual Studio developer shell with MSVC, the Windows SDK, CMake and Ninja. Windows Graphics Tools supplies the D3D12 debug layer for validation.

```powershell
cmake --preset release -B out/build/wave2-release -DVOXEL_ENABLE_CUDA=OFF
cmake --build out/build/wave2-release --parallel 6 --target VoxelRelease
ctest --test-dir out/build/wave2-release --output-on-failure

$app = '.\out\build\wave2-release\src\editor\EditorApp.exe'
& $app --backend auto --scene assets/scenes/Foundry.scene
& $app --backend dx12 --scene assets/scenes/Foundry.scene
```

With a compatible toolchain, configure a separate build directory with VOXEL_ENABLE_CUDA=AUTO or ON. Use `--backend cuda` to require the CUDA child. Auto checks child availability, PTX, driver and adapter compatibility in dual builds. The native-only build goes directly to DX12. The launcher can also retry DX12 after the CUDA child's designated boot failures. There was no CUDA hardware or compiler here to verify dual execution.

Run the following separately from the interactive editor. Each instance writes logs/engine.log.

```powershell
.\tools\validate_procedural_editor.ps1 -Build out/build/wave2-release
```

The validator runs the original editor with a fixed 1280 × 720 offscreen target, edits the in-memory scene and exits without saving. It checks startup, debug messages, GPU draw counts before and after the edit and undo, LOD changes, residency and five captures in each backend mode. The normal interactive path has no screenshot readback.

### Using the editor

- Hold the right mouse button over the Viewport, move the mouse to look and fly with WASD. Q/E move vertically, Shift boosts, the wheel changes speed and middle drag pans.
- Select an item in World Outliner. Expand **Heart of the foundry** to select **Crucible**. Press F to frame it. Use Move, Rotate, Scale or Details to edit. Ctrl+Z and Ctrl+Y traverse the original command history.
- **+ Add** places a new primitive in a procedural layer in front of the camera. Change its layer blend to Subtract and position it through a solid to cut a cavity. Existing operator slots and reparenting are available. Fresh children inherit the operator's frame. Reparenting an existing object preserves its world pose when decomposable.
- Geometry Cache shows selected units, residency and GPU vertex usage. Change **Colour by cascade**, isolate individual LODs, or open Density Cache. Viewport modes include wireframe, albedo, normals, roughness, metallic and depth. The display mask only changes draws.
- Use Save As for variants. Open validates the new procedural registry before replacing the current one. The DX12 layout is stored separately in editorLayoutDx12.ini.

## Architecture and capability matrix

[EditorApp](../src/editor/editorApp.cpp), [EditorRenderer](../src/editor/editorRenderer.cpp), [EditorUI](../src/editor/editorUI.cpp) and [EditorScene](../src/editor/editorScene.cpp) were still present. Wave 1 connected these only to EditorCuda. Its native executable ran an engine viewer with a swap-chain output pass and an editor camera. The two editor targets now consume the same [source list](../src/editor/editorSources.cmake). [NativeDX12.cmake](../cmake/NativeDX12.cmake) links the native components and excludes the CUDA translation units. The CUDA target retains [its existing configuration](../src/editor/CMakeLists.txt).

| Area | Status on DX12 | Ownership and limits |
|---|---|---|
| Window, dock host, input, editor camera, selection, Details, gizmos and undo | Shared | EditorApp runs the original frame loop. EditorRenderer renders HybridPipeline to the scene target sampled by ImGui. The swap chain presents the UI. |
| Scene, transforms and CSG | Shared | EnTT registry, version 1 SceneSerializer, CsgTree, CsgCompiler, procedural primitive bounds and CsgSpatialIndex. Shape parameter and transform signatures detect changes even at unchanged bounds. |
| Boot and shutdown | Migrated | BootTask loads the scene and creates native resources on its worker. Main-thread finalization binds callbacks and the render packet. Shutdown joins boot, drains GPU work and releases geometry before the renderer. |
| Editor file operations | Migrated | File menu Open parses a private registry asynchronously. Save captures the scene JSON and writes on a worker. Completion checks edit state. CLI save retains the original explicit synchronous save path. |
| Density and culling | Migrated | The live registry feeds per-page CSG bytecode into computeDensity.hlsl. The GPU evaluates SDFs and union, subtraction, intersection, smooth union and smooth subtraction. An empty field starts as air. No sidecar or canvas is needed. |
| Coarse filtering and size limits | Simplified | Four tetrahedral samples per coarse voxel approximate a box filter. LOD0 uses the original sample. Up to 32 primitives, 128 nodes, 128 instructions and eight stack entries. Larger grids above 327,680 cells skip the CSR index and use conservative bounds. Invalid programs keep the last accepted field and log a diagnostic. |
| Scheduling | Shared | VistaManager builds cubic shells. Ancestor expansion, VirtualGeometryFrame and its coarse-first addition, fine-first eviction and matching logic drive the native ledger. All axes use X-derived spacing. |
| Residency and editing | Migrated | Dx12EditorWorld adapts the backend to EngineContext. Density refresh compares accepted trees, including removals. The manager invalidates intersecting page and halo regions at every cascade and refreshes the vista even at a stationary camera. Grid replacement resets derived mappings, retaining the startup buffer budget. |
| Native ledger, mesh and LOD transitions | Simplified | 1,536 coupled GPU density slots and mesh handles, 24 admissions per tick. The Wave 1 sink also drops remaining cold leaves. Coarser parents cover pending groups. Transient MC face caps can show steps. Smooth stitching and CUDA's full mesh budget governor remain open. |
| GPU execution | Migrated | HLSL count, scan, MC emit, unconditional survivor compaction and indirect commands. Graphics waits on compute publication. Compute waits for graphics before reusing a vertex buffer. CPU diagnostics read completed frame slots. |
| Profiling and visualization | Shared / migrated | Original profiler, G-buffer debug pass, draw isolation, cascade tint and density slot views. Selected units include pages that mesh empty. GPU counts lag until their readback fence completes. |
| PageID, ray picking, probes, geometry recording/replay | Bypassed | The native cache uses vista-only visibility. CUDA has the SVO visibility, probe and trace integrations. Selection on DX12 is via the hierarchy. |
| CUDA simulation and interop | Bypassed | EditorVoxelWorld normally initializes CudaManager, SimulationEngine, SVO storage, streams, imported resources and shared fences. Native startup avoids these, the CUDA layer load/save hooks, the context rebind and CUDA teardown. |
| Play, physics integration, particles, erosion, sculpting, voxelization, persistent and compressed layers, asset placement | Unsupported | Gated on the native UI, command line or scene validator. The CUDA-side services remain separate. The retired heightfield canvas stays disabled. |

The [roadmap](../ARCHITECTURE_ROADMAP.md) describes both guarantees and future work. The native integration uses the landed four-phase ordering, ancestor protection, stable handles, matched publication, unconditional compaction and pull-based regeneration. Edits change the authoritative scene. They neither pin nor allocate cache pages. Phase 1 excludes stale entries from both resident hits and victim candidates, phase 2 assigns slots, phase 3 updates the inactive ledger and phase 4 generates and publishes the GPU packet. A reusable ledger output vector now clears each frame to prevent stale victim candidates. Full spatial hashing, analytic leaf integration, sparse transition meshing, the planned procedural primer and the autonomous brush workflow are outside this migration.

## Foundry and validation evidence

Foundry has 16 primitives, 11 operators and five live procedural layers. The hollow gate surrounds a sphere, the plinth has two passage cuts, and the chimneys and causeway contain additional subtractions. A 64 × 16 × 64 grid spans 1,024 × 256 × 1,024 metres. LOD0 voxels measure 0.5 m and chunks span 16 m. No geometry asset, serialized density layer, elevation input, precomputed mesh or compressed container participates.

The route holds at (−109, 78, −187), approaches (0, 24, −62) and retreats to (0, 138, −370). It aims at (0, 25, 0). At frame 46 the editor selects and raises the sphere 30 m and records the transform command. At frame 86 the editor undoes that command. The first 125 frames keep the camera fixed.

| Frame | Requested | Resident | Selected units | Drawn vertices |
|---|---:|---:|---|---:|
| 30 | 32 | 57 | L1 × 8, L2 × 24 | 165,504 |
| 60, moved | 32 | 57 | L1 × 8, L2 × 24 | 161,712 |
| 120, undone | 32 | 57 | L1 × 8, L2 × 24 | 165,504 |
| 210 | 244 | 325 | L0 × 184, L1 × 60 | 1,279,296 |
| 300 | 8 | 21 | L3 × 8 | 34,092 |

The two Release runs on Intel UHD Graphics 630 matched on logged frame, GPU and streaming counters and PNG hashes at frames 45, 85, 125, 210 and 300. Both recorded 409 fills and 388 evictions. Eight fallback parents covered the first frame. No sampled broken chains, uncovered requests, mesh overflow or D3D12 debug warnings or errors were reported. These measurements establish repeatability on one GPU. They do not prove pixel-perfect seams or parity with CUDA.

| Run | Mean wall frame | Peak wall frame | Final working set | Final private bytes | Final DXGI local usage |
|---|---:|---:|---:|---:|---:|
| Forced DX12 | 20.60 ms | 183.54 ms | 1,280 MiB | 1,251 MiB | 1,209 MiB |
| Auto fallback | 20.45 ms | 175.91 ms | 1,280 MiB | 1,251 MiB | 1,209 MiB |

Timing includes validation captures, CPU work and presentation. DXGI local usage on this integrated adapter and process memory can overlap. Do not sum them. Native density reserves 220,796,928 bytes for 33³ samples per slot including halos. The two mesh buffers hold 6,710,886 vertices each, 805,306,320 bytes combined.

Local evidence is under out/trial2/{auto,dx12} and out/trial2/matching-results.txt from the out/build/w2 Release build. The interactive run uses the same binary. A live window inspection showed Foundry, the outliner, Details, Statistics and Geometry Cache. Computer Use stopped on Escape before the selection click could be verified and returned the same stop on retry. The live process continued independently. In out/w2live.log, frames 7200 and 7890 show the same 57 resident pages and LOD mix but a change from 165,504 to 170,652 drawn vertices after CSG updates. During subsequent navigation residency reached 249 at frame 8130 and 121 at frame 8220. These logs confirm live updates and streaming but do not identify which individual UI controls were used.

### Clean Release checks

The clean build at out/build/wave2-release used MSVC and the release preset with VOXEL_ENABLE_CUDA=OFF. The local out/deps.cmake preload pointed FetchContent at cached dependency sources. It reused no build objects. Both executable import lists in out/wave2-imports.txt are CUDA-free. See out/wave2-clean.log and out/build/wave2-release/Testing/Temporary/LastTest.log. All three CTest entries ran and passed.

| Test | Coverage |
|---|---|
| NativeVoxelContracts | 300 tests in 40 suites, including editor files, undo, CSG transforms, spatial culling, halo invalidation, residency, vista and frame contracts. |
| NativeMeshGPU | All 256 MC cases, survivor compaction, replacement and cap coverage under the debug layer. |
| NativeDensity | All 14 Wave 1 hybrid probes plus real GPU readback of five CSG modes, 5,445 shared-face comparisons, translated and removed shapes, sparse occupancy and filtered coarse sampling. No D3D12 errors. |

The density hash samples only part of the pool. It stayed constant for the central edit, so the edit check uses changed and restored GPU vertex counts at a fixed camera. The separate density regression checks actual sample values returned by the shader.

[Mountain.scene](../assets/scenes/Mountain.scene) is unchanged. The explicit Mountain invocation and import flag retain the original Wave 1 viewer. This wave ran the existing mixed RAW/CSG and GPU mesh tests, without running a Mountain scene or generating any Mountain assets.

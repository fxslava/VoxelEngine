# 00 — Architecture overview

## What the engine is

A GPU voxel engine whose world is authored as a **CSG tree of procedural primitives**,
turned into **density bricks** by CUDA, kept resident through a **virtual-memory paging
system with 11 LOD cascades**, meshed by **batched Marching Cubes**, and drawn by a
**DX12 bindless deferred renderer** through `ExecuteIndirect`.

Two things distinguish it from a conventional voxel renderer, and both drive the whole
design:

1. **Density is not stored, it is *derived and cached*.** The durable truth is the CSG
   tree (plus baked `VoxelLayer` sidecars). Every resident density page is a mirror that
   can be dropped and regenerated. `[confirmed]` — `DensityPager::setRegenerator`
   (`src/compute/svo/densityPager.cpp:243`), wired to `VoxelGenerationSource::generate`
   at `src/compute/simulationEngine.cpp:220`.
2. **What is meshed is decided by what the screen asked for.** The rasterizer writes a
   packed `(chunk, cascade)` id per 8×8 tile; that readback is the primary driver of both
   density residency and geometry baking. `[confirmed]` —
   `src/renderer/passes/pageIdFeedbackPass.cpp`, `src/shaders/pageid_feedback.hlsl`.

## Build targets and dependency direction

```mermaid
graph TD
    core[engine_core<br/>logging, window, ECS data, profiler, contracts]
    rhi[engine_rhi<br/>D3D12 device, PSOs, bindless, staging]
    physics[engine_physics<br/>Jolt]
    compute[engine_compute<br/>CUDA, SVO, streaming, codec, mesher]
    renderer[engine_renderer<br/>render graph + passes]
    app[DX12App<br/>src/main.cpp]
    editor[EditorApp<br/>src/editor]
    tests[CudaAlgoTests]

    rhi --> core
    physics --> core
    compute --> core
    compute --> rhi
    renderer --> compute
    renderer --> rhi
    app --> renderer
    editor --> renderer
    editor --> physics
    tests --> renderer
```

`[confirmed]` — `CMakeLists.txt:124-275`, `src/editor/CMakeLists.txt`.

The dependency runs strictly one way: everything under `src/editor` may include engine
headers; **no engine target may include an editor header**, which is why there is no
editor entry in `cmake/ProjectSources.cmake`. `[confirmed]` —
`src/editor/CMakeLists.txt:9-13`.

`engine_compute` is ~38 kLOC of the ~82 kLOC total and is where essentially all of the
architecture lives. `src/compute/svo/` alone holds the CSG evaluator, both pagers, the
codec, the mesher, the vista and the geometry frame.

## The two applications, and which one is real

| | `DX12App` (`src/main.cpp`) | `EditorApp` (`src/editor/main.cpp`) |
|---|---|---|
| renderer | `renderer::dx12Renderer` | `editor::EditorRenderer` (offscreen scene target + ImGui) |
| frame driver | `core::Engine::run` (`src/core/engine.cpp:202`) | `EditorApp::run` (`src/editor/editorApp.cpp:1522`) |
| drives the geometry cache? | **no** | **yes** |
| fence schedule | ad-hoc arithmetic inline | `core::frameSyncFor` / `withoutSimulation` |

**`VoxelRenderManager::updateGeometryCache()` — the entry point to the entire four-phase
virtual geometry frame — has exactly one caller, and it is in the editor**
(`src/editor/editorVoxelWorld.cpp:1240`). `[confirmed]` by exhaustive grep.

`core::Engine` therefore runs the particle sim graphs and `extractRenderData`, but never
`m_geometry.update()`: no `buildNeeded`, no residency planning, no meshing, no
compaction. It is a legacy/secondary path. **Read `EditorApp` as the engine's real
composition root.** `[inference]`, but a strong one — it is also the only path that
uses `core::FrameSyncValues`.

## The frame, at a glance (editor path)

```mermaid
sequenceDiagram
    participant UI as Main thread
    participant CU as CUDA streams
    participant GQ as D3D12 direct queue

    UI->>UI: ImGui build, editor actions, camera
    UI->>UI: voxelizeService.update() (poll bake worker)
    Note over UI: sync = frameSyncFor(simTimeline)

    UI->>CU: waitOnSyncFence(simWait) on main / extract / geometry
    UI->>CU: VoxelStreamer::update(eye)      [own stream]
    UI->>UI: tickDensityPaging()              [bookkeeping only]
    UI->>CU: updateGeometryCache() → 4-phase frame [geometry stream]
    UI->>CU: geometry->fenceInto(extractStream)
    UI->>CU: extractRenderData(camera)        [extract stream]
    UI->>CU: signal simSignal                 [main stream]

    UI->>UI: renderer.render(): build render graph
    UI->>GQ: Wait(simFence, drawWait)
    UI->>GQ: ExecuteCommandLists
    UI->>GQ: Signal(simFence, drawSignal)
    UI->>GQ: Present() → flush() (blocks until GPU idle)
```

`[confirmed]` — `src/editor/editorApp.cpp:1642-1740`,
`src/editor/editorVoxelWorld.cpp:1184-1250`, `src/editor/editorRenderer.cpp` (render).

The last line is the single most consequential fact about frame pacing:
`graphicsDevice::present()` calls `flush()`, which signals and then **blocks the CPU
until the queue is idle**. `[confirmed]` — `src/rhi/device/graphicsDevice.cpp:112-121`,
`src/rhi/device/d3d12CommandQueue.cpp:57-59`. There is no frame pipelining on the D3D12
side. See [05](05-execution-and-sync.md) and [09](09-risks-and-debt.md).

## The address space

| concept | size | constant |
|---|---|---|
| voxel page (chunk) | 32³ bytes = 32768 B | `SVO_PAGE_DIM`, `SVO_PAGE_VOXELS` |
| page pool slot | 32768 B — identical | `UnifiedPagePool::kPageBytes` |
| coarse page | 32³ at a cascade's step | `kCoarsePageBytes` |
| sector | 4×4×4 = 64 pages | `kSectorEdge`, `kPagesPerSector` |
| packet (waterfall tier) | 4×4×4 = 64 chunks | `kChunksPerPacketEdge` |
| cascades | 11 | `SVO_MAX_LODS` |
| legacy mip chain | 3 (32/16/8) | `SVO_LEGACY_LODS`, `SVO_LOD_DIM` |

**32768 is load-bearing.** An arena slot, a pool page, a codec data block and a packet
chunk are all exactly this. `[confirmed]` — `static_assert` in
`src/compute/memory/unifiedPagePool.h:31` and `src/compute/svo/coarsePageSpace.h:21`.

A cascade `L` unit spans `2^L` chunks per axis (`coarseGroupSpan`). A `PageKey` packs
`(cx, cy, cz, lod)` into a `uint64_t` as three sign-extended 20-bit coordinates plus a
4-bit cascade. `[confirmed]` — `src/compute/svo/cascadeBudgetCoordinator.h:13-45`.

A page-table entry is either a physical page index or one of five sentinels:

```
EMPTY (0xFFFFFFFF) · SOLID (…FE) · FALLBACK (…FD) · COMPRESSED (…FC) · L2_AVAILABLE (…FB)
```

`svoPageIsResident(s) := s < L2_AVAILABLE`; `svoPageIsPending(s)` is exactly
`{COMPRESSED, L2_AVAILABLE}` — "exists but not readable". The device mirrors these in
`src/kernels/svo_page_state.cuh` and the two are held together by `static_assert`.
`[confirmed]` — `src/compute/svo/svoManager.h:27-64`.

## Coordinate conventions

The chunk grid is **uniform in the X-derived voxel size on all three axes**.
`getVoxelSizeY()`/`getVoxelSizeZ()` describe the authored box, not the lattice; every
kernel that places density takes one `voxelSize` and uses X's. `[confirmed]` — the rule
is stated in `ARCHITECTURE_ROADMAP.md` governing rule 5 and observed in
`VoxelRenderManager::extractRenderData` (`voxelStep = worldConfig.getVoxelSizeX()`,
`src/compute/svo/voxelRenderManager.cpp:1927`). A cubic test world hides the whole class
of bug this creates.

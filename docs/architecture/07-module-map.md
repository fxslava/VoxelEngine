# 07 — Module map and dependencies

## Where to look for what

| question | file |
|---|---|
| how does a frame run? | `src/editor/editorApp.cpp:1522` (`run`), `src/editor/editorVoxelWorld.cpp:1184` (`extractForCamera`) |
| what gets meshed this frame? | `src/compute/svo/virtualGeometryManager.cpp:534` (`buildNeeded`), `:1555` (`update`) |
| how is a density page filled? | `src/compute/svo/densityPager.cpp` — `makeResidentStreamed` (the window), then `makeResidentComposed` (LOD0 only) |
| how is a coarse cascade filled? | `src/compute/svo/coarsePager.cpp` (`makeResident`) — a cube lookup and a copy, nothing else |
| what decides which sectors are read? | `src/compute/streaming/streamingManager.cpp` (`sweepDirtyZones`) |
| how is a cache addressed spatially? | `src/compute/streaming/toroidalTable.h` (`slotOf` / `find` / `setOrigin`) |
| what is drawn, and in what order? | `src/compute/svo/vistaRenderManager.cpp`, `src/compute/svo/meshResolution.cpp` |
| where do CSG programs come from? | `src/compute/svo/csgCompiler.cpp`, `src/compute/svo/csgEvaluator.cpp` |
| how does a layer get baked? | `src/compute/svo/offlineVoxelizer.cpp`, `src/compute/svo/voxelizeTask.cpp` |
| how is a container compressed? | `src/compute/cuda/voxelEncoder.cpp`, `src/kernels/voxel_encoder.cu` |
| how do fences line up? | `src/core/frameSync.h`, `src/editor/editorVoxelWorld.cpp:1225` |
| how is a pass added to the frame? | `src/renderer/passes/hybridPipeline.h`, `src/renderer/graph/renderGraph.cpp` |

## Core classes, one line each

### `engine_compute` / svo

| class | responsibility |
|---|---|
| `SvoManager` | page tables (fine + 11 coarse, double-buffered), the mip pools, `LodSampling`, the `UnifiedPagePool`, world config |
| `UnifiedPagePool` | one FIFO ring of 32 KiB VRAM pages tagged by owning cascade |
| `CascadeBudgetCoordinator` | the ledger: `PageKey -> page`, visibility, resident-children, per-cascade stats |
| `GlobalPageManager` | front door over the ledger: `planResidency`, pins, eviction veto chain |
| `CoordinatorResidency` | adapts the ledger to `DensityArena`'s slot-choice interface; the veto and pin sink |
| `DensityArena` | slot table: `macroIdx -> slot`, pins, LRU ticks, refault window |
| `DensityPager` | LOD0 residency: the toroidal window first, then the composer (durable edit, banked sector, CSG + layer blend, mip rebuild) outside a baked footprint |
| `CoarsePager` | cascade 1..10 residency: one lookup in the cascade's toroidal cube and one 32 KiB copy. Its CSG fill and layer blend are dormant code with no callers |
| `VoxelGenerationSource` | the `Regenerator`: CSG + layer composite into one page |
| `DensityCompositor` | blends baked layers into a composited page; owns the layer pin scope |
| `CsgTree` / `CsgCompiler` / `CsgEvaluator` | scene → flat tree → per-box program → GPU fill |
| `CsgSpatialIndex` | SVO-aligned occupancy index; the empty-space oracle |
| `RockModifierSystem` | live edits; owns the authoritative `CsgTree` for the runtime |
| `OfflineVoxelizer` / `VoxelizeTask` | the bake, on private scratch, on a worker |
| `VoxelLayer` / `VoxelLayerRegistry` / `VoxelLayerFile` / `VoxelLayerCache` | a baked layer: sectors, `.voxel` sidecar, unpack cache |
| `SectorEncoder` / `SectorDecoder` | container in/out, with pinned staging and masked decode |
| `GpuBitstreamCache` | compressed containers resident in VRAM, as a byte ring; addressed by key *and* by 11 toroidal sector cubes over double-buffered indirection |
| `BitstreamArena` | host L2: size-classed blocks, LRU over `Warm` only |
| `TieredBitstreamStore` | warm-then-durable dispatch behind `IBitstreamStore` |
| `SectorBitstreamStore` / `CascadeSectorSpace` / `SectorSpace` | sector addressing and per-cascade sector storage |
| `VoxelStreamer` | **dormant**: radial prefetch, not driven from the frame path; `fenceAgainst` is still live |
| `ToroidalPageCache` | 11 nested toroidal cubes of decoded 32 KiB pages; the O(1) read `makeResident` takes |
| `VirtualGeometryManager` | the four-phase frame; owns the mesher, the vista and the geometry stream |
| `VirtualGeometryFrame` | the pure-data half: queues, sorting, matching. Device-free and unit-tested |
| `VistaManager` | the cubic clipmap: what is *guaranteed* to be resident |
| `VistaRenderManager` | the top-down draw traversal, plugs and holes |
| `MeshResolution` | per-chunk records of `MeshRun` per cascade; draw lists; the budget sweep |
| `PingPongMeshCache` | the vertex pool: scratch, two buffers, indirection table, compaction |
| `MeshBuilder` | the MC kernels, per-chunk and batched |
| `MeshBlockAllocator` / `MeshBudget` | size-classed free lists and the capacity plan |

### `engine_compute` / streaming

`PacketSpace`, `PacketStore`, `PacketIoThreadPool`, `RamStagingCache`,
`VramPacketManager`, `WaterfallStreamerSystem`, `WaterfallBitstreamStore`,
`VoxelPacket`, `PacketContainer`, `PacketDecodePlan` — the second hierarchy, for
sculpted density. See [03](03-streaming-and-residency.md).

| class | responsibility |
|---|---|
| `ToroidalTable` | the addressing primitive: `cell mod dim`, an occupant key per slot, origin shift and dirty-zone enumeration. Header-only, device-free, unit-tested |
| `StreamingManager` | **the sole injector on the spatial path**: owns disk I/O, bitstream upload, decode, background compaction, and its own non-blocking CUDA stream. Both pagers read the window it fills |
| `StreamingManager::LayerSectorStore` | an `IPacketStore` over the `.voxel` sidecars, so `PacketIoThreadPool` drives them — this is [10](10-open-questions.md) Q3 option (a), landed |

`ToroidalTable` and `StreamingManager` live in `streaming/` while the caches they drive
(`ToroidalPageCache`, `GpuBitstreamCache`) live in `svo/`. That is the seam Q3 asked for:
the transport is shared with the packet hierarchy, the density representation is not.

### `engine_renderer`

`renderGraph` (virtual resources, auto-barriers, transient pooling), `rgBuilder`,
`HybridPipeline` and the passes: `ComputeTessellationPass`, `GeometryPass`,
`IndirectVoxelPass`, `PageIdFeedbackPass`, `WorldPosProbePass`, `LightingPass`,
`DebugViewPass`, `GridPass`, `CursorBoxPass`, `TransparentPass`, `TAAPass`, `OutputPass`.

### `engine_rhi`

`graphicsDevice`, `d3d12CommandQueue`, `d3d12CommandList`, `GpuTimestampProfiler`,
`bindlessRegistry`, `poolDescriptorAllocator`, `linearDescriptorAllocator`,
`renderTargetManager`, `stagingManager`, `dynamicBufferManager`, `PipelineManager`,
`psoSystem`, `shaderSystem`, `shaderReflector`, `rootSignatureBuilder`,
`commandSignatureBuilder`.

## The interfaces that define the seams

Six abstractions carry the architecture. Each is small, and each exists to keep a policy
out of a mechanism:

| interface | implemented by | keeps apart |
|---|---|---|
| `IGeometryLedger` | `VirtualGeometryManager`, `GlobalPageManager::LedgerView` | "what is resident" from "what to do about it" |
| `IGeometryPhaseSink` | `VirtualGeometryManager` | the phase *ordering* (pure data, testable) from the phase *work* |
| `IArenaResidency` | `CoordinatorResidency`, `VoxelLayerCache::RoundRobinSlots` | the slot table from the eviction policy |
| `IPageEvictionVeto` / `IPagePinSink` | `GlobalPageManager`, `CoordinatorResidency` | the ledger from the cascade that owns a page |
| `IBitstreamStore` | `HostBitstreamStore`, `BitstreamArena`, `TieredBitstreamStore`, `WaterfallBitstreamStore` | the pager from where bytes live |
| `IMeshRunSource` | `PingPongMeshCache` | the record table from the vertex pool |

`[confirmed]`. `VirtualGeometryFrame` implementing nothing but pure functions over these
is why `VirtualGeometryQueueTest` / `MatchTest` / `FrameTest` can assert the ordering laws
against fakes with no device at all.

## Test coverage as an architecture signal

`ctest` registers ~30 named groups over one binary. Which of them are **device-free** is
itself architectural information — it says which policies were successfully separated
from mechanism:

Device-free: `SceneIdentity`, `MeshBlockAllocator`, `MeshCacheEmptyMemo`, `CascadeBudget`
(3 fixtures), `PageResidencyPlanner`, `FrameSync`, `VirtualGeometry` (3 fixtures),
`Vista`, `VistaRender`, `SvoRayPicker`, `DensityBand`, `VramBudget`.

Needs CUDA + D3D12: `VoxelBake`, `VoxelBakePaged`, `VoxelizedGeometry`,
`StarvedMeshPool` / `StarvedScratch`, `ChunkBoundaryPadding`, `CacheReplay`.

`[confirmed]` — `CMakeLists.txt:340-420`.

**Trap:** a `--gtest_filter` that misses a fixture leaves it dark under ctest rather than
failing. Several registrations name three fixtures in one filter; check the entries
against their files when adding a fixture. Also: running `cmd /c run_tests.bat` from a
POSIX shell exits 0 without running ctest — invoke `ctest` directly.

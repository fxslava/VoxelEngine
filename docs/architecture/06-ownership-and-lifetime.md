# 06 — Resource ownership and lifetime

## The ownership tree (editor path)

```mermaid
graph TD
    APP[EditorApp]
    ER[EditorRenderer]
    EVW[EditorVoxelWorld]
    SE["compute::SimulationEngine"]

    APP --> ER
    APP --> EVW
    APP --> SCENE["EditorScene and entt registry"]
    APP --> CTX["core::EngineContext"]

    ER --> DEV["rhi::graphicsDevice"]
    ER --> RTM[renderTargetManager]
    ER --> FG[renderGraph]
    ER --> PIPE["HybridPipeline (unique_ptr)"]
    ER --> ASSETS[AssetManager]
    ER --> STAGE[stagingManager]

    EVW --> CUDA[CudaManager]
    EVW --> SE
    EVW --> OV[OfflineVoxelizer]
    EVW --> VT[VoxelizeTask]
    EVW --> WF["Waterfall tier: PacketStore, PacketIoThreadPool,<br/>RamStagingCache, VramPacketManager,<br/>WaterfallStreamerSystem, WaterfallBitstreamStore"]
    EVW --> PL["pendingLayer (unique_ptr)"]

    SE --> SVO[SvoManager]
    SE --> VOX[Voxelizer]
    SE --> MB[MeshBuilder]
    SE --> VRM[VoxelRenderManager]
    SE --> RMS[RockModifierSystem]
    SE --> VS[VoxelStreamer]
    SE --> GPM[GlobalPageManager]
    SE --> DP[DensityPager]
    SE --> CP[CoarsePager]
    SE --> VLR[VoxelLayerRegistry]
    SE --> CSI[CsgSpatialIndex]
    SE --> SSQ[SectorStreamQueue]
    SE --> DC[DensityCompositor]
    SE --> VGS[VoxelGenerationSource]
    SE --> WARM[BitstreamArena L2]
    SE --> TIER[TieredBitstreamStore]
    SE --> SS["SectorBitstreamStore and CascadeSectorSpace"]

    SVO --> UPP[UnifiedPagePool]
    VRM --> VG[VirtualGeometryManager]
    VRM --> PP[PingPongMeshCache]
    VRM --> MR[MeshResolution]
    VG --> VISTA[VistaManager]
    VG --> VRENDER[VistaRenderManager]
    VG --> MESHER[MeshBuilder m_mesher]
```

`[confirmed]` — `src/editor/editorApp.h`, `src/editor/editorVoxelWorld.h`,
`src/compute/simulationEngine.h:60-100`, `src/compute/svo/voxelRenderManager.h`.

Everything under `SimulationEngine` is a `unique_ptr` held by value in that one object.
Nothing else owns any of it; all other references are raw non-owning pointers handed in
by setters (`setDensityPager`, `setCoarsePager`, `setStreamQueue`, `setPageManager`,
`setLayerRegistry`, `setCompositor`, `setRegenerator`, ...).

**This makes destruction order load-bearing and manual.** `SimulationEngine::destroy()`
(`simulationEngine.cpp:554-600`) unwires before it deletes, in a specific order:

1. `waitForVoxelWorkIdle()` — `cuCtxSynchronize`.
2. Null out the callbacks first: `setRegenerator(nullptr)`, `setCompositor(nullptr)`,
   `setVoxelLayers(nullptr)`, `setStreamQueue(nullptr)`.
3. Destroy the generation source and compositor, then the stream queue and layers.
4. Then the renderer, streamer, rock system, pagers.
5. Then the stores (`sectorStore`, `densityStore`, `densityWarmCache`), then the
   voxelizer, then `SvoManager` (which owns the pool everything pointed into).
6. Finally the external semaphore and the two events.

`[confirmed]`. Adding a new cross-reference without adding its unwire step to this
function is the standard way to introduce a shutdown crash here.

## Lifetime classes

### 1. Process-lifetime, single owner

`CudaManager` (context, two streams, kernel modules), `graphicsDevice`,
`UnifiedPagePool`, `SvoManager`'s page tables and coarse pools. Created once, destroyed at
teardown. The pool base pointer is handed out as a raw `CUdeviceptr` and every consumer
addresses it by index — `pageAddress(i) = base + i * 32768`.

### 2. Slot-recycling pools (the interesting ones)

| pool | unit | who chooses the victim | how a stale reference is prevented |
|---|---|---|---|
| `UnifiedPagePool` | 32 KiB page | `CascadeBudgetCoordinator` via `GlobalPageManager::planResidency` | the ledger tells the mirror: `onPageRevoked` / `onUnbound` |
| `DensityArena` | arena slot (1:1 with a page for the main pager) | `IArenaResidency::chooseSlot` — `CoordinatorResidency` or `RoundRobinSlots` | `slotOf(macroIdx)` is the only way in; a slot is never addressed directly |
| `PingPongMeshCache` blocks | vertex run | Phase 3 eviction + the capacity sweep | **tag + key**: `resolveRun` returns nothing unless both match |
| `GpuBitstreamCache` | ring bytes | position (`written - writtenAt > capacity`) | tombstones keep the reader stream alive for fencing |
| `SectorDecoder` staging | pinned bytes + event | position, bounded by bytes **and** count | 256 events, 16 MiB |
| `BitstreamArena` | size-classed host block | LRU over `BitstreamClass::Warm` only | `Durable` and `Voxelized` entries are never LRU-evicted |
| `renderTargetManager` | D3D12 texture/buffer | free-list + `kRetentionFrames = 2` | retired resources hold a queue fence value |

`[confirmed]` across the respective headers.

**Rule:** a handle into any of these is *not* an identity. Every one of them pairs the
index with something that survives recycling — a key, a generation, a monotonic byte
counter, or a fence value. A design that adds a new pool and skips that pairing will
reproduce the class of bug that `MeshRun::storageKey` exists to close.

### 3. Fence-guarded D3D12 resources

`renderTargetManager::retireTexture/retireBuffer` stamp the current queue fence value on
a resource before it goes on the retired list; `flushRetired(waitForGpu)` reclaims only
what the GPU has passed. `[confirmed]` — `src/rhi/memory/renderTargetManager.h:58-83`.

`renderGraph::compile()` acquires physical resources from the pool for every non-imported
virtual resource, and on failure **flushes retired transients and retries once** before
dropping the frame rather than recording passes against a resource that does not exist.
`[confirmed]` — `src/renderer/graph/renderGraph.cpp:120-155`.

### 4. Shared CUDA/DX12 resources

Every one holds three things that must live and die together:

```
rhi::gpuBuffer*   dx      // the D3D12 resource
CUdeviceptr       device  // the CUDA view
CUexternalMemory  extMem  // the import handle
```

Seen in `VoxelRenderManager` (tile args, tile instances, per-cascade mesh commands, patch
index buffer, smooth pools) and `PingPongMeshCache` (`m_dxBuffer[2]`, `m_dBuffer[2]`,
`m_extMem[2]`, plus the table triple). `[confirmed]`.

`importResource` in the render graph takes a `gpuResource*` and its current state.
A historical bug worth remembering: `importResource` never set `isBuffer`, and the type
confusion crashed `getUavIndex` — a null guard could not have caught it, because the
pointer was valid and simply the wrong kind.

### 5. Worker-owned, handed over at completion

`pendingLayer` (a whole `VoxelLayer` with its arena, sector store and cache) is created on
the main thread, filled by the bake worker, and either registered or dropped whole on
completion. `VoxelizeTask` owns a **deep copy** of the `CsgTree` for the duration
(`m_tree = std::make_unique<CsgTree>(tree)`) so the live scene may be edited while the
bake runs. `[confirmed]` — `voxelizeTask.cpp:46`.

## When may a page be reused?

This is the question the four-phase frame exists to answer, and the answer is structural
rather than dynamic:

- **A density page** may be reused when Phase 3 revoked it. Nothing reads it after that
  point in the tick, because Phase 4 only reads pages Phase 3 committed and
  `flipTables()` published. `[confirmed]` — `virtualGeometryFrame.cpp:225-228`.
- **A mesh block** may be reused when `releaseRun` unlinked it by identity *and* the next
  `compactAndSwap` has run. Because compaction is unconditional, that is at most one
  frame.
- **A ping-pong buffer** may be written when the queue has passed `drawSignal` of the
  frame that read it — enforced by `waitOnSyncFence(simWait)` on the geometry stream.
- **A `VoxelStreamer` page index** is quarantined for `pageReuseDelayTicks = 4` ticks
  after retirement. That is a *heuristic delay, not a fence*. `[confirmed]` —
  `src/compute/svo/voxelStreamer.h:57`, `drainRetired()`.

## Lifetime hazards to keep in view

- **Callback captures raw `this`.** `setRegenerator`, `setChunksChangedCallback`,
  `setVistaOccupancy`, `setAstProbe`, `setSectorFaultHandler` and the `EngineContext`
  command lambdas all capture bare pointers. None is weak. The unwire order in
  `destroy()` is the only thing keeping them valid.
- **`EngineContext` is a bag of raw pointers** filled in twice — once in
  `Engine::initialize` and once across `EditorVoxelWorld::initializeCompute` /
  `EditorApp::finalizeBoot`. Panels reach the engine only through it (push status, pull a
  request); no panel owns an engine pointer. `[confirmed]` —
  `src/core/engineContext.h`.
- **ImGui SRV descriptors** are tracked in a file-static `std::unordered_map` guarded by a
  file-static mutex, keyed by CPU handle pointer. `[confirmed]` —
  `src/editor/editorRenderer.cpp:30-58`. Correct, but global state outside any owner.

# Terrain storage, streaming and residency

Start here for a missing page, a cold flythrough, a stale cache entry or a Vista request that never reaches a mesh. [Terrain geometry](terrain-geometry.md) starts at density composition and follows the draw. [Terrain compute backends](../backends/terrain-compute.md) locates device work and queue ownership.

## Keep the identities separate

| Identity | Owner and meaning |
| --- | --- |
| `TerrainDesc` and `VoxelChunkKey` | `TerrainStore` owns revisioned layers and reads. Height identity includes layer, XZ and LOD, with an inclusive Y range. A masked voxel brick owns a single XYZ cell at its LOD. Legacy `VoxelDataProvider` stores separate edit data. [Terrain descriptors](../../src/compute/svo/terrainStore.h), [provider API](../../src/compute/svo/voxelDataProvider.h). |
| `PageKey` | `makePageKey` packs three signed coordinates and a cascade. Callers must track the coordinate convention. `VistaManager::publish` supplies **fine-grid anchors**. `parentKeyOf` operates on **cascade units**, as do the adaptive planner and native ledger. The CUDA mesh ledger also uses anchors at its boundary. [Key encoding](../../src/compute/svo/cascadeBudgetCoordinator.h), [Vista publishing](../../src/compute/svo/vistaManager.cpp), [CUDA conversion](../../src/compute/svo/virtualGeometryManager.cpp), [DX12 conversion](../../src/dxcompute/virtualGeometry.cpp). |
| Raster PageID | `packPageId` / `pageIdChunk` carry a 32-bit logical observation. Interpret the index at its LOD using the receiving backend's feedback conversion. Raster observations are delayed and distinct from cache addresses. [PageID ABI](../../src/core/pageIdFeedback.h), [feedback pass](../../src/renderer/passes/pageIdFeedbackPass.cpp). |
| Physical page, slot, mesh run | A grant authorizes backing storage. Payload readiness, a mesh publication, and draw selection each follow separately. Native `Residency::isResident` and `drawable` expose this distinction. CUDA density arena states track density lifetime. `PingPongMeshCache::resolveRun` tracks vertex ranges. [Native ledger](../../src/dxcompute/residency.h), [CUDA slots](../../src/compute/svo/densityArena.h), [mesh indirection](../../src/compute/svo/pingPongMeshCache.cpp). |

`SvoWorldConfig` and `coarseGroupSpan` define the base 32³ density brick, 11 cascades and each cascade's power-of-two spatial extent. The LOD0 physical payload is 32 KiB. A legacy per-chunk mip chain has 32³, 16³ and 8³ payloads and different ownership from the spatial cascade chain. CUDA sentinel words such as `SVO_PAGE_COMPRESSED` and `SVO_PAGE_L2_AVAILABLE` exceed valid physical indices and are classified as pending by `svoPageIsPending`. [World and sentinels](../../src/compute/svo/svoWorldConfig.h), [cascade units](../../src/compute/svo/coarsePageSpace.h), [device sentinel definitions](../../src/kernels/svo_page_state.cuh).

## Persistent and streamed sources

- Open, recover, export, and inspect authored content with `TerrainStore::open`, `read`, `saveTo` and `revision`. The store can overlay a writable journal on an immutable base. `read` returns shared immutable contributions or a state such as `Pending`; a render tick must retain any bytes it hands to staging through that transfer. `viewGeneration` includes transient previews and withdrawals; durable `generation` is used for save validation. For further authoring and history, follow [edits and persistence](../contracts/edits-persistence.md). [Terrain store](../../src/compute/svo/terrainStore.cpp).
- `VoxelLayerRegistry`, `VoxelLayerFile` and `SectorDecoder` are the baked layer registration, backing-file and decode boundaries. A sector is a 4×4×4 group of cascade cells. CUDA `StreamingManager::resolveSector` chooses a streamed layer and skips raw-only sources. Native `Density::stage` uses its own source objects and reads the needed sectors or journal contributions for a job. [Registry and source contracts](../../src/compute/svo/voxelLayer.h), [baked file](../../src/compute/svo/voxelLayerFile.h), [sector geometry](../../src/compute/svo/sectorSpace.h), [codec](../../src/compute/svo/sectorCodec.h), [native source](../../src/dxcompute/density.cpp).

```mermaid
flowchart LR
    W[CUDA camera chunk] --> T[Shift toroidal windows]
    T --> Q[Sweep unresolved sectors]
    Q --> L[Packet I/O workers]
    Q --> R[Compressed GPU ring]
    L --> D[Decode on streaming stream]
    R --> D
    D --> P[Decoded page cube]
    P --> A[Density and coarse pagers]
    E[Journal and live CSG] --> A
    A --> M[Geometry residency and meshing]
```

`SimulationEngine::bringUpStreaming` wires both CUDA pagers to the window. `tickStreaming` uses the project's X-derived uniform pitch for all three axes and calls `StreamingManager::update`. That tick shifts windows, refreshes layer sources, drains completions, services decodes, sweeps unresolved sectors and advances bitstream compaction. `PacketIoThreadPool` performs queued file reads. `drainCompletions`, `serviceDecodes` and `currentSource` protect against old epochs, stale bindings and work that no longer belongs to the window. `ToroidalPageCache::claimSector` acquires occupied cells in slot order and `releaseSector` rolls back a failed decode. `ToroidalTable` uses modulo indexing plus coordinate and bounds checks. `GpuBitstreamCache::bindSector` and `pollCompaction` manage compressed bytes upstream of the decoded window. [Frame wiring](../../src/compute/simulationEngine.cpp), [streaming tick](../../src/compute/streaming/streamingManager.cpp), [workers](../../src/compute/streaming/packetIoThread.h), [decoded cache](../../src/compute/svo/voxelLayerCache.cpp), [toroidal indexing](../../src/compute/streaming/toroidalTable.h), [compressed ring](../../src/compute/svo/gpuBitstreamCache.cpp).

For CUDA coarse baked density, inspect `CoarsePager` and the window before editing the mesher. Fine density checks `DensityPager::makeResidentStreamed` and `makeResidentBatched`. Live composition and raw layer reads have different readiness and invalidation from streamable baked coverage. Keep the `anyStreamedCovers` predicate used by `bringUpStreaming` precise. Applying stream ownership to raw-only coverage can make a fine page wait for a read the window will never issue. The editor ticks `WaterfallStreamerSystem::update` when its separate packet subsystem is ready. The older radial `VoxelStreamer::update` is described in the editor call site as dormant in this frame path. [Coarse pager](../../src/compute/svo/coarsePager.cpp), [fine pager](../../src/compute/svo/densityPager.cpp), [editor tick](../../src/editor/editorVoxelWorld.cpp), [Waterfall](../../src/compute/streaming/waterfallStreamer.cpp).

## Vista, budgeting and evictions

`VistaManager::computeBoxes` aligns the shells to the next live level and `publish` emits camera demand. `AdaptiveResidency` refines demand using feedback and source occupancy. Explicit `VistaRequest` handles carry scene-scoped, world-space closed bounds, owner, priority, target and resources. `TerrainStore::vistaInterests` exposes normalized `SpatialInterest` entries, including pending authoring regions. The priority scheduler propagates interest onto feasible camera work and dependencies. Use page grants, mesh publication and raster observations to establish those later states. `acknowledgeVista` retires eligible pending interest only once a backend has a feasible cover at the observed watermark. [Vista traversal](../../src/compute/svo/vistaManager.cpp), [adaptive demand](../../src/compute/svo/adaptiveResidency.h), [request API](../../src/compute/svo/spatialInterest.h), [interest state](../../src/compute/svo/terrainStore.cpp).

- **Enforced in CUDA density.** `GlobalPageManager::planResidency` delegates grants and eviction to `CascadeBudgetCoordinator`. The unified physical pool supplies pages, with per-cascade residency and eviction vetoes. A pinned page or one required by resident children can block an otherwise available eviction. `CoordinatorResidency` bridges page ownership and local arena slots. Inspect free grants, density binds and pins separately from vertex runs. [Global planner](../../src/compute/svo/globalPageManager.cpp), [cascade coordinator](../../src/compute/svo/cascadeBudgetCoordinator.cpp), [arena binding](../../src/compute/svo/coordinatorResidency.cpp), [physical pool](../../src/compute/memory/unifiedPagePool.cpp).
- **Enforced in native DX12.** `Residency::invalidate` clears handles on a grid change and marks affected retained pages dirty on local change. `readyForHandoff` and `preserveCover` guard revision-coherent transitions. A skipped addition can leave the prior draw useful. Compare density capacity, planned jobs, ready entries and selected cover. [Native ledger](../../src/dxcompute/residency.h), [native scheduling](../../src/dxcompute/virtualGeometry.cpp).

## Triage and validation

| Symptom or change | Minimum checks |
| --- | --- |
| Page missing only during motion | Verify Vista shell and logical PageID first. For CUDA compare window origin, sector coverage, in-flight reads, stale completions and pager bind. For DX12 compare `Density::occupied`, `stage` and residency admission. A covered window hole can still be waiting on I/O or decode. |
| Page disappears after edit or scene switch | Check local content revision, dirty retirement and grid reset before inspecting draw flags. Compare the selected cover with the previous publication. |
| Thrash at steady camera | Confirm sector/window churn independently of density and vertex budgets. Compare unavailable supply, ancestor/interest protection and prepared-but-deferred work. |
| New persistent page format | Follow the producer, reader and downstream staging layout for every affected backend. Validate round-trip, truncated inputs and smooth boundary ownership. |

Recommended checks from a private build, after compiling the relevant targets:

- CUDA `ctest --test-dir "$env:ISOLITH_BUILD_DIR" -R '^(ToroidalStreaming|ToroidalWindowPlacement|ClipWindowContainment|GpuBitstreamCache|CoarsePageSpace|DensityPager|CascadeBudget|VistaMipGuarantee|PageIdFeedback)$' --output-on-failure`. [Registrations](../../CMakeLists.txt), [toroidal tests](../../tests/suites/test_toroidal_streaming.cpp), [pager tests](../../tests/suites/test_density_pager.cpp).
- Native `ctest --test-dir "$env:ISOLITH_BUILD_DIR" -R '^NativeVoxelContracts$' --output-on-failure`. Cases cover base/delta recovery, Vista handles, retained interest, hidden-child handoff and starvation. [Native registrations](../../cmake/NativeDX12.cmake), [journal cases](../../tests/suites/test_terrain_store.cpp), [native residency cases](../../tests/suites/test_dx12_residency.cpp).
- For runtime diagnosis compare matched route, input revision, warm-up, adapter and backend. Keep request, grant, mesh publication and raster observation counts separate. The [Vista counter audit](../architecture/vista-counter-audit.md) and [CUDA residency history](../architecture/17-vista-and-cuda-residency.md) provide older trace conventions and dated findings.

Related contracts: [spatial and page identity](../contracts/spatial-pages.md), [GPU execution](../contracts/gpu-execution.md).

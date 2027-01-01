# Terrain geometry and LOD handoff

Start here when density is present and the visible surface has holes, seams, stale shapes or sudden LOD changes. For missing input pages, start with [terrain streaming](terrain-streaming.md). For stalls or allocation changes, use [terrain compute backends](../backends/terrain-compute.md).

## Pipeline and ownership

```mermaid
flowchart LR
    V[Occupied Vista roots and delayed raster observations] --> P[Refine and plan a cover]
    P --> D[Stage density and positive halo]
    D --> M[Count and emit Marching Cubes runs]
    M --> C[Publish a coherent mesh cover]
    C --> G[Indirect terrain passes]
    G --> V
```

| Read when | Implementation |
| --- | --- |
| A procedural primitive changes density or bounds | `CsgTree` owns logical nodes and transforms. `CsgCompiler` builds operations, and `CsgSpatialIndex` screens candidates with conservative bounds. `csgCoarseQueryBounds` accounts for coarse sample reach. [Tree](../../src/compute/svo/csgTree.h), [compiler and query](../../src/compute/svo/csgCompiler.h), [spatial index](../../src/compute/svo/csgSpatialIndex.h). |
| Authored height or voxel changes fail to reach the surface | `TerrainStore::mayCross` can exclude proven uniform interiors. `filterHeightAncestors` produces coarser authored height tiles. `CudaTerrain::prepare` / `apply` and DX12 `Density::stage` take local contributor snapshots. Read the latter for positive halo and local revision checks. [Journal and occupancy](../../src/compute/svo/terrainStore.cpp), [height import and filtering](../../src/compute/svo/terrainImport.cpp), [CUDA stamp](../../src/compute/svo/cudaTerrain.h), [native density](../../src/dxcompute/density.cpp). |
| Scheduling chooses the wrong work | `VirtualGeometryFrame::phase1` and `phase2` build and match admission and eviction queues. `takeRefresh` prioritizes dirty work separately. `AdaptiveResidency::selectCover` selects ready coverage for requested leaves. [Frame planner](../../src/compute/svo/virtualGeometryFrame.cpp), [adaptive planner](../../src/compute/svo/adaptiveResidency.h). |
| CUDA density exists but its mesh is absent | `VirtualGeometryManager::applyOperations` resolves admission against density readiness. `flipTables` precedes meshing. `meshOperations` and `publishBatch` estimate, generate and accept completed work. `MeshBuilder::generateBatchAsync` reaches the CUDA count and generation kernels. [CUDA frame](../../src/compute/svo/virtualGeometryManager.cpp), [CUDA mesher](../../src/compute/svo/meshBuilder.cpp), [device kernels](../../src/kernels/mc.cu). |
| Native density exists but its mesh is absent | `VirtualGeometryManager::applyOperations`, `flipTables` and `meshOperations` drive native staging, handoff and submission. `Density::record` dispatches `Generate`. `Mesh::record` dispatches `Count`, `ScanPages`, cap/fallback work, `Compact`, `CopySurvivors` and `Emit` for the draw. [Native frame](../../src/dxcompute/virtualGeometry.cpp), [compute bindings](../../src/dxcompute/mesh.cpp), [density shader](../../src/shaders/computeDensity.hlsl), [Marching Cubes shader](../../src/shaders/computeMesh.hlsl). |
| Mesh exists but visual coverage differs from the ledger | `VistaRenderManager::buildCover` and `MeshResolution::buildDrawLists` select CUDA runs. Native `Residency::readyForHandoff` and `preserveCover` feed the native render packet. `IndirectVoxelPass` consumes geometry. `PageIdFeedbackPass::drainReadback` returns the raster observations. [CUDA cover](../../src/compute/svo/vistaRenderManager.cpp), [CUDA draw lists](../../src/compute/svo/meshResolution.cpp), [DX12 ledger](../../src/dxcompute/residency.h), [DX12 packet](../../src/dxcompute/renderPacket.h), [draw pass](../../src/renderer/passes/indirectVoxelPass.cpp), [feedback](../../src/renderer/passes/pageIdFeedbackPass.cpp). |

The CPU owns scene and terrain revisions, culling inputs, demand, admission and record metadata. GPU work samples or composes density, counts vertices, emits runs and builds or consumes indirect arguments. CUDA CPU logic also observes retired estimates to commit matching runs. Native DX12 records a batched GPU compute submission with GPU placement, indirect command generation and sampled diagnostics from a retired frame. Both paths keep the draw source alive until graphics has consumed it. [GPU execution contract](../contracts/gpu-execution.md).

## Invariants for seams and fallback

- **Enforced in native density staging.** A page samples the owning brick plus the positive face, edge and corner contributors needed by the 33³ lattice. `Density::stage` captures the owners from one checked local revision and reports pending work before admission. A slot lookup for a neighbouring page cannot substitute for its sample ownership. CUDA `VirtualGeometryManager::fillResidency` and friends assemble their own density neighbourhood. Validate boundary edits and delayed data on both backends. Altering the neighbourhood can produce fine seams, a temporarily empty mesh or an incorrect contact surface. [Native staging](../../src/dxcompute/density.cpp), [CUDA preparation](../../src/compute/svo/virtualGeometryManager.cpp), [boundary tests](../../tests/suites/test_mesh_cache.cpp), [published contact tests](../../tests/suites/test_terrain_publication.cpp).
- **Enforced for adaptive coverage.** Coarse prerequisites are included in admission. The renderer selects a coherent partition from ready runs. Native `Residency::preserveCover` can keep previously drawn children while a coarser needed run is older. `readyForHandoff` checks side effects of hidden refresh. CUDA also checks the prepared neighbourhood slots and sampled content revisions and validates the promoted run before unlinking the matched mesh victim in `publishBatch`. Dropping this protection can re-expose stale edits or overlap parent and children. Validate cold sibling arrival, reverse LOD motion, repeated preview and hard budget pressure. [Native handoff](../../src/dxcompute/residency.h), [shared cover](../../src/compute/svo/adaptiveResidency.h), [CUDA cover](../../src/compute/svo/vistaRenderManager.cpp), [handoff tests](../../tests/suites/test_dx12_residency.cpp).
- **Enforced in edit refresh.** Journal changes are local. Native `tick` marks retained entries dirty by local density revision and recomputes demand for a changed source. CUDA `contentRevision`, `invalidateChunk` and `publishBatch` guard the corresponding operations. A regional edit must account for halo owners and all affected ancestors. A section through a uniform turned-away surface can also require the underlying density. Look for changes to logical revisions separately from staged or selected work. [Native tick](../../src/dxcompute/virtualGeometry.cpp), [CUDA frame](../../src/compute/svo/virtualGeometryManager.cpp), [frame-isolation tests](../../tests/suites/test_virtual_geometry_frame.cpp).
- **Observed fallback routes.** An unavailable or over-budget fine family can display resident coarser geometry. Native cap and pressure logic appears in `CountFallbackCaps` and `Compact`; CUDA `VistaRenderManager::requestPlug` and `MeshResolution` show its corresponding choices. Height tiles are authored density contributors. The old GPU canvas initialization `SvoManager::initGlobalCanvas` returns false, while the modern journal's `TerrainKind::Height` is sampled by both backends. A statement that “heightmaps are off” in the old canvas code applies to that canvas. [Native shader](../../src/shaders/computeMesh.hlsl), [CUDA render cover](../../src/compute/svo/vistaRenderManager.cpp), [legacy canvas gate](../../src/compute/svo/svoManager.cpp), [active height payload](../../src/compute/svo/terrainStore.h).

## Debugging routes

- **LOD pop without a queue stall.** Follow `AdaptiveResidency` → actual wanted roots/families → native `preserveCover` or CUDA `buildCover` → selected LOD and raster IDs. A lower material LOD or sky/fog transition belongs to the corresponding material or graphics pass. `tools/w17_lod_check.py` is a material graph check.
- **Fine seams after a brush stroke.** Compare local before/after revision at the shared boundary, dirty face and sibling refresh selection, GPU count and the retired draw. Probe another backend if the seam appears immediately after dispatch.
- **Mesh overflow or long fallback at fixed camera.** Confirm density residency and compare required vs emitted vertices. On DX12 inspect `GeometryBudget` and shader `Preflight` output before changing physical storage. On CUDA inspect `MeshResolution::enforceBudget` and `PingPongMeshCache` live vertices.
- **Add a new density or marching feature.** Trace scene source and bounds through both producers, keep halo and cell-ownership rules, then validate native and CUDA near a page boundary and under insufficient mesh capacity.

Suggested validation commands after private builds:

```powershell
ctest --test-dir "$env:ISOLITH_BUILD_DIR" -R '^(NativeVoxelContracts|NativeTerrainIsolation|NativeDensity|NativeMeshGPU)$' --output-on-failure
ctest --test-dir "$env:ISOLITH_BUILD_DIR" -R '^(VirtualGeometry|MarchingCubesTopology|VistaRender|ChunkBoundaryPadding|StarvedMeshPool|MeshEvictionGovernor)$' --output-on-failure
```

The first set includes native on-device density and mesher targets. The second uses the CUDA-enabled configuration. Use a matched camera/replay and retired trace in addition to contract tests for any visual or timing claim. [Native registrations](../../cmake/NativeDX12.cmake), [CUDA registrations](../../CMakeLists.txt), [native trace and allocator](../w83-allocator.md), [earlier geometry architecture](../architecture/04-virtual-geometry.md).

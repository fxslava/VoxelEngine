# 01 — End-to-end data flow

One picture per stage boundary, because the interesting failures live at the seams.

## The whole pipeline

```mermaid
graph LR
    subgraph Authoring
        ECS[entt registry<br/>VoxelRock / Sphere / Cave /<br/>ProceduralLayer components]
        TREE[CsgTree<br/>csgTree.cpp]
        ECS -->|rebuild| TREE
    end

    subgraph Density
        PROG[CsgProgram<br/>csgCompiler.cpp]
        EVAL[CsgEvaluator<br/>csg_eval.cu]
        LAYER[(VoxelLayer<br/>baked .voxel sectors)]
        SM[StreamingManager<br/>own stream, own I/O threads]
        CUBE[ToroidalPageCache<br/>11 nested clipmap cubes]
        POOL[UnifiedPagePool<br/>32 KiB pages in VRAM]
        TREE --> PROG --> EVAL --> POOL
        LAYER -->|PacketIoThreadPool| SM
        SM -->|SectorDecoder| CUBE
        CUBE -->|makeResident: 32 KiB VRAM copy| POOL
        EVAL -.->|LOD0 only, outside a baked footprint| POOL
    end

    subgraph Geometry
        VG[VirtualGeometryManager<br/>four-phase frame]
        MC[MeshBuilder<br/>mc.cu batched MC]
        PP[PingPongMeshCache<br/>two DX12 vertex pools]
        POOL --> VG --> MC --> PP
    end

    subgraph Render
        VRM[VoxelRenderManager<br/>draw lists + indirect args]
        RG[renderGraph via HybridPipeline]
        GB[G-buffer, lighting, TAA, output]
        PP --> VRM --> RG --> GB
    end

    GB -.->|PageID feedback readback| VG
    GB -.->|PageID feedback readback| POOL
```

The dotted edges are the point. **The pipeline is a loop, not a line**: what the
rasterizer saw last frame is what gets density and geometry this frame.

⚠️ **`StreamingManager` is the sole injector of baked density.** It is the only thing that
reads a file, uploads a container or launches a decode; `makeResident` is a passive reader
of the cube it fills. There is no feature flag and no second driver.

The dotted `EVAL` edge is the one exception and it is **LOD0 only**: a bake cannot contain a
live CSG tree or an edit made since the bake, so `DensityPager` keeps its composer for
chunks *outside* every baked layer footprint. Cascades 1..10 have no such fallback — see
[03](03-streaming-and-residency.md).

## Stage 1 — Scene to CSG tree

`CsgTree::rebuild(registry, context)` walks the entt registry and produces a flat
`std::vector<CsgNode>` plus a post-order, resolved world transforms, solid bounds and
influence bounds. `[confirmed]` — `src/compute/svo/csgTree.h:88+`.

Three separate owners hold a `CsgEvaluator`, each with its own copy of the tree and its
own scratch:

| owner | purpose | stream |
|---|---|---|
| `RockModifierSystem::m_csg` | live edits, LOD0 regeneration | caller's (main) |
| `CoarsePager::m_csg` | coarse cascade fill — **dormant, no callers** | geometry |
| `OfflineVoxelizer::m_csg` | the bake | its own, on a worker |

⚠️ `CoarsePager::m_csg` is **never dispatched**. `makeResident` is a lookup and a copy;
`fillGroup` has no callers. The evaluator is still constructed and still owns its scratch,
and the fill code is preserved deliberately — it is the only coarse-cascade CSG the engine
has, and an unbaked world's far field has no other source. `CoarsePagerStats::fills` or
`subdivided` above 0 means something revived it. Measured on `voxelized.scene`:
`Coarse L1: fills 0 ... blends 0`.

`RockModifierSystem::m_csg` and `OfflineVoxelizer::m_csg` are live and unaffected, and
`DensityPager` reaches the first of them through `VoxelGenerationSource` on the LOD0
composer path.

`[confirmed]` — grep for `CsgEvaluator m_csg`. This is deliberate: **`CsgEvaluator`
holds one scratch buffer and is safe for exactly one stream** (`ARCHITECTURE_ROADMAP.md`
governing rule 1; a fourth concurrent driver previously cost an illegal-address fault).

Notable property: **voxelizing a layer destroys the primitives it baked**, so a fully
baked world has an *empty* CSG tree. Anything that culls empty space must therefore ask
both the tree *and* the baked layer footprints — `CsgSpatialIndex::build(tree, config,
footprints, layerGen)` at `src/compute/simulationEngine.cpp:400-413`. `[confirmed]`

## Stage 2 — CSG to density page

```mermaid
sequenceDiagram
    participant VG as VirtualGeometryManager (Phase 3)
    participant DP as DensityPager
    participant AR as DensityArena / UnifiedPagePool
    participant ST as Bitstream stores
    participant GS as VoxelGenerationSource

    VG->>DP: makeResident(cx,cy,cz, stream, NonBlocking, BoundarySample)
    DP->>AR: acquire(macroIdx) gives slot, or Full
    DP->>DP: memset page to zero
    DP->>ST: decodeInto - TieredBitstreamStore, warm L2 then durable
    alt no bitstream
        DP->>ST: faultInSector - whole 64-page sector, masked
    end
    alt still nothing
        DP->>GS: regenerate(cx,cy,cz,pageIndex,stream)
        GS->>GS: CsgEvaluator plus DensityCompositor layer blend
    end
    DP->>AR: regenerateMipsBatch - generate_brick_mip_kernel, 32 to 16 to 8
    DP->>VG: setPageIndexForChunk then flushTableToGPU(stream)
```

`[confirmed]` — `DensityPager::makeResident`, `src/compute/svo/densityPager.cpp`.

The order matters and is the residency contract: **decoded bytes beat regeneration**,
and regeneration only happens when there is a `Regenerator` installed
(`allowsDiscard()`). A pager without one treats every write as user data that must not
be dropped.

### Stage 2 — the pager reads, it does not fetch

```mermaid
sequenceDiagram
    participant SM as StreamingManager (own thread-pool + stream)
    participant CUBE as ToroidalPageCache
    participant VG as VirtualGeometryManager (Phase 3)
    participant DP as DensityPager
    participant AR as DensityArena / UnifiedPagePool

    Note over SM,CUBE: ahead of the frame, asynchronously
    SM->>SM: shiftWindows - origin per cascade follows the camera
    SM->>SM: sweep dirty zone, submitRead on the I/O pool
    SM->>CUBE: drainCompletions, bindSector, decode on the streaming stream

    Note over VG,AR: inside the frame
    VG->>DP: makeResident(cx,cy,cz, stream, NonBlocking, BoundarySample)
    DP->>CUBE: find(0,cx,cy,cz) - three modulos and a compare
    alt miss
        DP-->>VG: ResidencyStatus::Missing - a hole, no slot taken
    else hit
        DP->>AR: acquire(macroIdx) gives slot, or Full
        DP->>AR: cuMemcpyDtoDAsync 32 KiB, cube slot to pool page
        DP->>VG: setPageIndexForChunk then flushTableToGPU(stream)
    end
```

`[confirmed]` — `DensityPager::makeResidentStreamed`,
`StreamingManager::update`.

The two halves never meet on the tick thread's critical path. Everything above the
`Note over VG,AR` line is asynchronous and budgeted; everything below it is O(1) and
allocation-free. `StreamingManager` is the **sole injector** of baked density: nothing
else opens a `.voxel` file, uploads a container, or launches `SectorDecoder`.

The `miss` branch is not quite the whole story at LOD0: a miss **outside** every baked
layer's footprint falls through to the composer sequence in the previous diagram, because
there is no window to wait for there. Inside a footprint it is a hole. `[confirmed]` —
`DensityPager::makeResident`, `SimulationEngine::bringUpStreaming`.

**A `Missing` is not a refusal.** `fillResidency` treats `ArenaFull` and `Invalid` as
refusals and lets the batch proceed on a `Missing`, so the traversal covers the hole by
drawing a coarser ancestor. Treating it as a refusal would stall the whole batch on the
slowest disk read in it, which is the blocking behaviour the rewrite exists to delete.
`[confirmed]` — `src/compute/svo/virtualGeometryManager.cpp`.

## Stage 3 — Density to mesh

The mesher never walks the density pool looking for work. It is handed a batch of
`(chunk, cascade)` pairs by Phase 2 and, for each wave, runs a four-kernel quartet over
a *shared* cell arena:

```
extract_mc_cells_batched_kernel   (render.ptx)  one block per chunk, writes into its slice
mc_batch_count_kernel             (mc.ptx)      per-cell vertex count over the concatenation
block_exclusive_scan_kernel       (compact.ptx) prefix sum
mc_batch_generate_kernel          (mc.ptx)      emits vertices into each chunk's own block
```

`[confirmed]` — `VirtualGeometryManager::flushMeshWave`,
`src/compute/svo/virtualGeometryManager.cpp:1254-1302`.

Sizing comes from a **separate estimate pass one launch earlier**
(`mc_estimate_batched_kernel`) whose counts are read back to the host through pinned
memory and waited on with `cuEventSynchronize`. That is the one place the frame loop
blocks on the device by design. `[confirmed]` —
`dispatchEstimate` / `waitForEstimate`, `src/compute/svo/virtualGeometryManager.cpp:1141-1230`.

Cross-chunk reads, not padding: there is no halo buffer. The Marching Cubes cell at a
chunk's far face reads the *neighbouring page* through `getVoxelDensityPlugged`, which
is why Phase 3 forces an 11-page neighbourhood resident per batched chunk (the 2x2x2
forward corner plus three backward faces). `[confirmed]` —
`gatherResidencyNeighbourhood`, `src/compute/svo/virtualGeometryManager.cpp:699-716`;
`src/kernels/svo_sampler.cuh`.

## Stage 4 — Mesh to pixels

```mermaid
graph TD
    PP[PingPongMeshCache<br/>buffer A / buffer B, 60 B vertex stride]
    TBL[Indirection table<br/>MeshSlice first,count]
    MR[MeshResolution records<br/>per macroIdx x cascade MeshRun]
    VRM["VoxelRenderManager::buildCachedMeshCommands"]
    CMD[DX12 buffers of D3D12_DRAW_ARGUMENTS<br/>one per cascade, double-buffered]
    IVP[IndirectVoxelPass<br/>ExecuteIndirect]

    PP -->|compactAndSwap writes| TBL
    MR -->|resolveRun by tag plus key| VRM
    VRM --> CMD --> IVP
    PP -->|IASetVertexBuffers activeBuffer| IVP
```

`[confirmed]` — `src/compute/svo/pingPongMeshCache.cpp:437-560`,
`src/compute/svo/voxelRenderManager.cpp:691-725`,
`src/renderer/passes/indirectVoxelPass.cpp:270-330`.

The draw list comes from `VistaRenderManager::drawList(lod)` — the *vista's* top-down
traversal — not from walking the cache. `[confirmed]` —
`VoxelRenderManager::activeDrawList`, `src/compute/svo/voxelRenderManager.cpp:687`.
The record walk (`MeshResolution::buildDrawLists`) still runs, but only to feed the
budget governor and the draw-resolution counters.

## Stage 5 — Pixels to residency (the feedback loop)

```mermaid
sequenceDiagram
    participant PS as pbr / voxel_shell / voxel_tile pixel shaders
    participant FB as PageIdFeedbackPass (compute)
    participant RB as Readback ring, frameCount slots
    participant VRM as VoxelRenderManager
    participant VG as VirtualGeometryManager
    participant DP as DensityPager

    PS->>PS: write GBuffer_WorldPos with w = kWorldPosGeometry
    FB->>FB: CSMain - 8x8 downsample, Halton-jittered pixel per tile
    FB->>FB: CSDedupClear / CSDedup - hash to at most 4096 unique pairs
    FB->>RB: CopyResource into slot frameIndex mod frameCount
    Note over RB: next frame
    RB->>VRM: drainReadback then submitPageVisibility(ids, count)
    VRM->>DP: notePageVisibility - LRU plus wanted list
    VRM->>VG: submitVisible - feeds buildNeeded
    VRM->>VRM: MeshResolution::setVisibleChunks
```

`[confirmed]` — `src/renderer/passes/pageIdFeedbackPass.cpp:104-180`,
`src/compute/svo/voxelRenderManager.cpp:2425-2466`.

**The sky bit is load-bearing.** `GBuffer_WorldPos.w` is the only signal that
distinguishes geometry from sky, and the render target must clear to
`kWorldPosNoGeometry = 0.0`. Clearing to 1.0 makes every sky tile request the
world-origin chunk. `[confirmed]` — `src/core/pageIdFeedback.h:19-25`, mirrored by the
`worldPos.w <= 0.0f` test in `src/shaders/pageid_feedback.hlsl`.

Overflow past `kPageIdMaxUnique = 4096` is dropped with a one-shot warning: unreported
chunks are simply not refreshed, which degrades the eviction ranking rather than
breaking correctness. `[confirmed]` — `src/renderer/passes/pageIdFeedbackPass.cpp:142-152`.

## The three ways a chunk gets into the needed set

`VirtualGeometryManager::buildNeeded()` (`src/compute/svo/virtualGeometryManager.cpp:534`)
is the single funnel. All three go through one `want()` filter that de-duplicates and
refuses anything in `m_emptyPairs`:

1. **PageID feedback** — what the screen actually sampled (`m_feedbackEnabled`).
2. **The vista** — `VistaManager`'s nested cubic clipmap shells, marked `guaranteed`.
3. **Plugs** — units the render traversal wanted and the cache did not hold.

`[confirmed]`. Turning feedback off is the documented way to isolate the vista and see
exactly what the clipmap shells cover.

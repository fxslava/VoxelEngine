# Virtual Geometry and Procedural Geometry — Architecture Reference

**Audited revision:** `develop` @ `d04448a`
**Previously audited at:** `f7de4f6`. §4.1, §4.2 and §10 were rewritten at the re-audit —
the static per-cascade page partition they described has been deleted from the engine.
**Scope:** the indirection, residency, caching and invalidation model behind the density
(voxel) pipeline and the geometry (mesh) pipeline.
**Method:** every claim below was read out of the source at the revision named above. Where the
existing design documents (`docs/virtualVoxelPaging/design.md`, `docs/packetStreaming/design.md`)
disagree with the code, the code wins and the difference is called out in §8.

> **Re-stamping rule.** This header names the revision every claim below was read at. A
> `docs:` commit that edits this file without re-reading it must not move that hash — a
> stale audit that *looks* current is worse than one that admits its age.

---

## 0. The one-paragraph answer

The engine is **not** a sparse octree, despite the `compute::svo` namespace. It is a stack of
**11 independent, world-anchored uniform page tables** — one per cascade — over a **single unified
32 KiB-page VRAM pool**, plus a **single unified vertex pool** for baked geometry. Cascades are
peers, not parents: cascade *L* is produced by **evaluating the CSG program directly at step
`baseVoxel · 2^L`**, never by downsampling its eight children. Hierarchy exists in exactly two
narrow places — an arithmetic parent lookup used as a *fallback sampler* when a page is missing
(`SvoParentCascade`), and the group-anchor arithmetic that maps a chunk to its coarse cell. An
edit **mutates the density cache in place** and **invalidates the geometry cache**; the two halves
behave differently on purpose.

---

## 1. Vocabulary

| Term | Meaning in this codebase | Size |
|---|---|---|
| **voxel** | one `uint8` density sample, iso at 127 | 1 B |
| **page** | the universal allocation unit: 32³ voxels | 32,768 B (`kCoarsePageBytes`) |
| **chunk / macro-chunk** | a LOD0 page and its cell in the LOD0 grid; `macroIdx = cy·gridX·gridZ + cz·gridX + cx` | 32³ base voxels |
| **cascade / LOD** | one of `SVO_MAX_LODS = 11` resolution levels ([svoManager.h:67](../../src/compute/svo/svoManager.h:67)) | — |
| **group / unit** | the cell of cascade *L*'s grid; covers `2^L` chunks per axis | one page |
| **sector** | 4×4×4 = 64 pages, the codec's batch and the L2 store's key ([sectorSpace.h:10](../../src/compute/svo/sectorSpace.h:10)) | 2 MiB raw |
| **packet** | 4×4×4 chunks, the disk-streaming unit of `compute::streaming` | 2 MiB raw |
| **run** | a contiguous block of baked vertices for one (chunk, LOD) pair | 60 B/vertex |

The `32768` constant is load-bearing and asserted in three places: an arena slot, a codec data
block and a packet chunk are all exactly one page
([coarsePageSpace.h:21](../../src/compute/svo/coarsePageSpace.h:21),
[unifiedPagePool.h:37](../../src/compute/memory/unifiedPagePool.h:37)).

---

## 2. Question 1 — How is the indirection structure implemented across LODs?

There are **four** independent indirection layers. They are separate on purpose; conflating them
is the most common way to mis-read this system.

### 2.1 Density indirection — one flat page table per cascade

`SvoManager` owns the tables.

| | LOD 0 | LOD 1…10 |
|---|---|---|
| Host mirror | `m_hostPageTable` (pinned) | `m_coarseHostTable[lod]` |
| Device table | `m_devicePageTable` | `m_coarseDeviceTable[lod]` |
| Cells | `gridX·gridY·gridZ` | `ceil(gridN / 2^lod)` per axis ([coarsePageSpace.cpp:10](../../src/compute/svo/coarsePageSpace.cpp:10)) |
| Index | `macroIdx` | `groupIndex`, same row-major formula |
| Initial fill | `SVO_PAGE_EMPTY` | `SVO_PAGE_COMPRESSED` |

Each entry is one `uint32`: **either a physical page index into the unified pool, or a sentinel**.

```
SVO_PAGE_EMPTY        0xFFFFFFFF   nothing here, and that is authoritative
SVO_PAGE_SOLID        0xFFFFFFFE   uniformly solid, no page needed
SVO_PAGE_FALLBACK     0xFFFFFFFD   heightmap column stamp, whole column
SVO_PAGE_COMPRESSED   0xFFFFFFFC   exists, evicted, recoverable
SVO_PAGE_L2_AVAILABLE 0xFFFFFFFB   exists in the L2 sector store, never yet resident
```

The predicates are the contract, not the numbers:
`svoPageIsResident(state)` is `state < SVO_PAGE_L2_AVAILABLE`; `svoPageIsPending()` is exactly the
"exists but is not readable *right now*" pair `{COMPRESSED, L2_AVAILABLE}`
([svoManager.h:28–65](../../src/compute/svo/svoManager.h:28)). The device mirror lives in
[svo_page_state.cuh](../../src/kernels/svo_page_state.cuh) and is held in sync by `static_assert`.

Table upload is a dirty-range flush, not a full copy: `markTableEntryDirty()` /
`markCoarseEntryDirty()` widen `[m_dirtyBegin, m_dirtyEnd)`, and `flushTableToGPU()` /
`flushCoarseTableToGPU(lod)` push only that span. `m_tableVersion` gives consumers a cheap
"did anything move" check.

### 2.2 The sampling descriptor

Kernels never learn which cascade they are on. They are handed `SvoManager::LodSampling`
([svoManager.h:208](../../src/compute/svo/svoManager.h:208)):

```cpp
struct LodSampling {
    CUdeviceptr pageTable, pool;
    uint32_t gridX, gridY, gridZ, dim;
    bool     coarse;
    CUdeviceptr parents; uint32_t parentCount;
};
```

`samplingFor(lod)` returns the coarse cascade if `coarseCascadeReady(lod)`, otherwise falls back to
the **legacy in-chunk mip pools** for `lod < SVO_LEGACY_LODS = 3` (dims 32/16/8), otherwise a null
descriptor. This is why the mesher, the estimator and the cell extractor are all cascade-blind:
they take `pageTable`, `pool`, `grid*` and `dim` and nothing else.

### 2.3 The parent chain — the only hierarchical link in the density path

`refreshParentChains()` builds, **for every base cascade**, a device array of
`SvoParentCascade{pageTable, pool, grid, pageDim, shift}` naming every coarser live cascade,
finest first ([svoManager.cpp:538](../../src/compute/svo/svoManager.cpp:538)). It is used by
`getVoxelDensityPlugged()` ([svo_sampler.cuh:92](../../src/kernels/svo_sampler.cuh:92)): when a
page reads as *pending*, the sampler walks up and reads the ancestor's voxel at `coord >> shift`
instead of returning air. The walk is bounded by `SVO_MAX_PLUG_DEPTH = 2` — an ancestor 8× coarser
is refused as meaningless.

This is a **read-time fallback**, not a tree. There are no child masks, no node pointers, no
allocation of interior nodes. `coarseGroupOf()` / `coarseGroupAnchor()` are pure integer
arithmetic on the grid.

### 2.4 Geometry indirection — a handle table over one vertex pool

`PingPongMeshCache` maps `(macroIdx, lod)` → handle → slice:

```cpp
static uint32_t meshKey(uint32_t macroIdx, uint32_t lod) {
    return (lod << 28) | (macroIdx & 0x0FFFFFFFu);   // pingPongMeshCache.h:137
}
struct MeshSlice { uint32_t firstVertex, vertexCount; };  // 8 B, stride written twice
```

`m_byKey` (CPU hash) → `m_blocks[handle]` → `m_table[handle]`, mirrored into the GPU buffer
`"PingPongMeshTable"` (`indirectionDevice()`). `MeshResolution` holds the per-chunk record —
`ResolutionRecord::lod[SVO_MAX_LODS]`, one `MeshRun` per cascade, plus `fallbackMask` and a
`generation` stamp.

> **Note on the draw path.** The GPU indirection table is published every time the layout moves,
> but **the current draw path does not read it**. `VoxelRenderManager` walks a draw list on the
> CPU and uploads `D3D12_DRAW_ARGUMENTS` into `m_dMeshCmds[frameSlot][lod]`, which
> `IndirectVoxelPass` fires with `ExecuteIndirect`
> ([indirectVoxelPass.cpp:329](../../src/renderer/passes/indirectVoxelPass.cpp:329)). The table is
> therefore *staged* for a future GPU-driven cull, not load-bearing today.
>
> **Whose list, though** — corrected at the `d04448a` re-audit. The commands are built from
> `VistaRenderManager::drawList(lod)`, the vista's own top-down traversal, not from
> `MeshResolution`'s record walk (`VoxelRenderManager::activeDrawList`,
> [voxelRenderManager.cpp:687](../../src/compute/svo/voxelRenderManager.cpp:687)).
> `MeshResolution::buildDrawLists` still runs every frame, but only to feed the budget governor
> and the draw-resolution counters. What is drawn is a function of the vista, which is what makes
> overlap unrepresentable rather than merely unlikely.

### 2.5 Storage indirection — sector keys

Compressed bitstreams are addressed by a packed key that carries the cascade:

```cpp
makeSectorKey(lod, sectorIndex) = (1u<<31) | (lod << 27) | sectorIndex   // sectorSpace.h:33
```

`CascadeSectorSpace` holds one `SectorSpace` per cascade, each mapping page index ↔ (sector, slot)
over that cascade's own grid. One key space spans all 11 cascades, which is what lets the L2
warm cache be a single budget (§4.3).

### 2.6 The feedback loop that drives all of it

`pageid_feedback.hlsl` reads the G-buffer world position on an 8×8 jittered tile grid, derives the
desired cascade from camera distance (`DesiredLodFor`), converts the world position to either a
chunk index or a coarse group index depending on `coarseCascadeMask`, and packs
`PackPageId(pageIdx, lod) = (lod << 28) | macroIdx`. A hash-and-compact pass reduces to ≤4096
unique ids ([core/pageIdFeedback.h](../../src/core/pageIdFeedback.h)). Those ids reach
`DensityPager::notePageVisibility()`, which touches the arena's LRU and queues non-resident pages.

A second, independent discovery path exists for the far field, and it is **radial rather than
directional**: `VistaManager`'s nested clipping cubes (and, at chunk granularity, `VoxelStreamer`'s
radial prefetch). Both take a position and no orientation, so a camera that spins finds geometry
that was already requested. A raymarcher — `SvoScout` — used to hold this job; it is deleted, and
what replaced it is described under *the vista* in ARCHITECTURE_ROADMAP.md.

---

## 3. Question 2 — Uniform grid or adaptive spatial structure?

**Uniform grids. Eleven of them. There is no octree, SVO or DAG anywhere in the tree.**

Concretely:

* Cascade *L* is a dense `uint32` array of `ceil(gridX/2^L) × ceil(gridY/2^L) × ceil(gridZ/2^L)`
  cells. For the shipping editor world (128×20×128 chunks) that is 327,680 cells at LOD0 down to a
  single cell at LOD10. Every cell exists whether or not anything is there — an absent page is a
  sentinel *value*, never an absent node.
* Every page at every cascade is **the same 32³ voxels**. Cascades differ only in **step**:
  `coarseWorldStep(v, L) = v · 2^L`, so a cascade-*L* page spans `32 · 2^L` base voxels =
  `2^L` chunks per axis ([coarsePageSpace.h:24](../../src/compute/svo/coarsePageSpace.h:24)).
* The grids are **world-anchored**, not camera-anchored. This is the one respect in which it is
  *not* a clipmap: cell 0 of every cascade sits at `worldMin` forever, and moving the camera
  changes which cells are resident, never where the cells are. That is what makes a cached mesh
  valid until the density under it changes, rather than until the camera moves.
* Adaptivity lives entirely in **residency** and **selection**: which pages are resident
  (`DensityArena` LRU per cascade), and which cascade's run is drawn per region
  (`MeshResolution::buildCoarseDrawLists`). The *structure* is fixed.

The only structures that look hierarchical:

| Looks like a tree | Actually is |
|---|---|
| `SvoParentCascade[]` | a read-time fallback list, depth-capped at 2, rebuilt per frame |
| `coarseGroupOf/Anchor` | integer divide and multiply by `2^L` |
| `generate_brick_mip_kernel` | a 2×2×2 box filter *inside one page*, legacy LODs only |
| `child_mask` in `voxel_encoder.cu:657` | the CA codec's 6-neighbour wave mask — unrelated to spatial hierarchy |

The `compute::svo` namespace and the `SVO_*` prefixes are historical. Nothing in the current
pipeline is sparse-voxel-octree.

---

## 4. Question 3 — Are the density and geometry caches truly unified pools?

### 4.1 Density VRAM — one buffer, one page size, **one ledger, no partition**

> **Rewritten at the `d04448a` re-audit.** This section previously described a static
> per-cascade page partition with eleven cascade-local LRUs. That is gone: commit
> `57f21fe` ("one ledger over the whole density pool, nothing reserved") deleted the
> reserves, and the reservations that briefly replaced them became ceilings and then were
> deleted too. `m_lod0Reserve`, `m_coarseReserve` and `CoarsePagerConfig::pagesPerCascade`
> no longer exist anywhere in `src/`.

`UnifiedPagePool` ([unifiedPagePool.h](../../src/compute/memory/unifiedPagePool.h)) is a single
`cuMemAlloc` of `pageCount × 32 KiB`, handed out through a free ring, with a one-byte
**owner tag per page** naming the cascade that holds it (`kNoOwner = 0xFF`). Every cascade's page
table stores indices into this one allocation, and `getCoarsePool(lod)` returns the *same base
pointer* for every cascade — the cascade separation is in the index, not the buffer.

The allocation policy is dynamic, and there is exactly one of it:

* **One ledger.** `CascadeBudgetCoordinator` owns the `PageKey -> page` map over all eleven
  cascades. `GlobalPageManager` is a thin facade over it plus one `CascadePageOwner` per
  cascade; it adds no second ledger and no second ranking.
* **Every cascade registers.** `DensityPager` registers cascade 0
  ([densityPager.cpp:82](../../src/compute/svo/densityPager.cpp:82)); `CoarsePager` registers
  1..N ([coarsePager.cpp:71](../../src/compute/svo/coarsePager.cpp:71)). The coordinator is
  built with `maxLod = SVO_MAX_LODS`
  ([simulationEngine.cpp:141](../../src/compute/simulationEngine.cpp:141)).
* **`CoarsePager` allocates nothing.** `makeResident()` reads `m_pages->pageOf(key)` and
  returns `ArenaFull` if the shared ledger has no page for it
  ([coarsePager.cpp:236](../../src/compute/svo/coarsePager.cpp:236)). All allocation happens
  upstream, in Phase 3's `GlobalPageManager::planResidency()`. The coarse pager is a *filler*,
  not an allocator.
* **There are exactly two `DensityArena`s in the engine**, and neither is per-cascade:
  `DensityPager::m_arena` (the LOD0 slot table, 1:1 with pool pages) and
  `VoxelLayerCache::m_arena` (a round-robin over decoded layer pages, deliberately outside the
  ledger because nothing else can name its slots).
* **A thrashing near cascade takes pages from an idle far one**, because they are drawn from
  the same free ring. What orders the contest is not a partition but the queue sort:
  coarse-first on addition, fine-first on eviction, with a resident-children veto.

**Verdict:** one physical pool, one uniform page size, one ledger, one ranking. Unified in
both senses — physical *and* "any cascade may grow into any other's memory at runtime".

Two exceptions worth knowing: the legacy mip pools `m_lodPools[1..2]` are separate `cuMemAlloc`s
outside the unified pool, and are dead whenever coarse cascades are up.

### 4.2 Geometry VRAM — genuinely unified, no partition at all

`PingPongMeshCache` is a single pool (double-buffered A/B for compaction) of 60-byte vertices,
default 1024 MiB, shared by **every cascade with no reservation whatsoever**:

* `appendMesh(macroIdx, lod, count)` bump-allocates from one scratch head; `promoteScratch()`
  copies scratch into the active pool at one head. There is no per-LOD budget or free list.
* Invalidations mark blocks dead; `compactAndSwap()` relocates **all** live blocks — of every
  cascade, interleaved — into the other buffer and rewrites the table. **There is no dead-fraction
  threshold.** It runs unconditionally, every frame, and the buffers swap even when there was
  nothing to move ([pingPongMeshCache.cpp:437](../../src/compute/svo/pingPongMeshCache.cpp:437)).
  The stated reason is that a conditional compaction is a scheduling variable you have to reason
  about on every frame it does *not* run. `deadFraction()` survives as a statistic only.
* Relocation is legal precisely because a run's vertices are stored in **cascade-local voxel
  units** and the world transform is applied per-LOD at draw time, and because the index buffer was
  dropped (`out_indices[i] = i` was redundant). A block is therefore freely relocatable by a flat
  `cuMemcpyDtoD`.
* The per-LOD numbers in `PingPongMeshCacheStats` (`promoteRefusalsByLod`, `scratchRefusalsByLod`)
  are diagnostics only; they do not gate allocation.

Pressure is applied by a *policy* layer instead of a partition: `MeshResolution::enforceBudget()`
runs `planMeshBudget()` and drops the runs that exceed `MeshBudgetCeiling::budgetVertices`
([meshBudget.h:16](../../src/compute/memory/meshBudget.h:16)).

> **Capacity is the only input.** The ceiling is 85% of the pool's vertex capacity and nothing
> else ([voxelRenderManager.cpp:476](../../src/compute/svo/voxelRenderManager.cpp:476)). This
> section previously said the planner was handed the engine's distance bands and deleted any run
> whose unit had fallen behind its cascade's ring — that was the treadmill, and commit `2cf8536`
> removed it. Distance now only *orders* the sweep once the ceiling is already breached; it
> demotes nothing on its own, and a nonzero sweep count is real memory pressure rather than a
> camera that moved. The `m_bandsKnown` gate went with the bands: the pool can overflow before the
> first band table arrives.

`MeshBlockAllocator` — the size-classed segregated-free-list allocator with 45 classes — is **not**
used by this cache. It backs `VramPacketManager` in the packet-streaming subsystem only.

### 4.3 The compressed tiers

| Tier | Class | Unified across cascades? |
|---|---|---|
| L2 warm (host RAM) | `BitstreamArena` behind `SectorBitstreamStore` | **Yes** — one `budgetBytes`, keys carry the cascade |
| Durable (host) | `HostBitstreamStore` / `TieredBitstreamStore` | Yes, keyed by macro index (LOD0 edits) |
| Layer sidecar (disk) | `VoxelLayerFile` (`.voxel`) | Yes, per layer, all cascades in one file |
| Packet waterfall (disk→RAM→VRAM) | `compute::streaming::*` | Yes, but LOD0-only today |

---

## 5. Question 4 — Do LODs have different spatial sizes, and does a coarse LOD require its 8 children?

**Different spatial sizes: yes. Requires 8 children: no — and this is the single most important
architectural decision in the density pipeline.**

### 5.1 The sizes

| Cascade | Voxel step | Page span | Chunks per page | Grid cells (128×20×128 world) |
|---|---|---|---|---|
| 0 | `v` | 32 v | 1 | 327,680 |
| 1 | `2v` | 64 v | 8 | 40,960 |
| 2 | `4v` | 128 v | 64 | 5,120 |
| … | `2^L·v` | `32·2^L` v | `8^L` | `ceil(N/2^L)³` |
| 10 | `1024v` | 32,768 v | ~10⁹ | 1 |

Note `getVoxelSizeX()` is the grid pitch for **all three axes** — the world grid is X-uniform;
`getVoxelSizeY()` is not the pitch and using it misplaces geometry by a whole chunk row.

### 5.2 Generation is per-cascade and independent

`CoarsePager::fillGroup()` ([coarsePager.cpp:310](../../src/compute/svo/coarsePager.cpp:310)):

```cpp
const CoarseFillLaunch fill = coarseFillFor(groupIndex, lod, gridX, gridY, gridZ, voxelSizeX);
CsgEvaluator::CsgFillTarget target;
target.pool      = m_svo->getCoarsePool(lod);
target.pageDim   = fill.pageDim;      // always 32
target.voxelStep = fill.voxelStep;    // baseVoxel · 2^lod
target.lod       = lod;
m_csg.evaluateInto(m_fillParams, m_fillRefs, kDensityBandVoxels * fill.voxelStep, stream, target);
```

One page, one launch, **one direct evaluation of the CSG program at that cascade's step**. No
child page is read, mapped, pinned or required to exist. The narrow-band width scales with the
step so the SDF band stays 2 voxels wide at every cascade
([rockContracts.h:19](../../src/compute/svo/rockContracts.h:19)).

The offline bake does the same thing: `OfflineVoxelizer::voxelizeSector()` loops cascades 0…10 and
evaluates each into private scratch at `voxelizeStep(config, lod)` with `bandMetres` widened by
`2^lod`, then encodes that cascade's sector
([offlineVoxelizer.cpp:81](../../src/compute/svo/offlineVoxelizer.cpp:81)). A voxelized layer
therefore ships **all 11 cascades as first-class data**, and a coarse page of that layer is served
by `decodeGroup()` (decode the layer's own cascade-*L* sector) or `blendLayersInto()` — again, never
by downsampling LOD0.

### 5.3 The one real downsample, and its scope

`generate_brick_mip_kernel` ([svo.cu:28](../../src/kernels/svo.cu:28)) is a 2×2×2 box average from
`srcDim` to `dstDim` **within a single page's own storage** — 32³ → 16³ → 8³. It feeds the legacy
mip chain (`SVO_LEGACY_LODS = 3`) used only when coarse cascades are off, and it consumes 8 child
*voxels*, not 8 child *chunks*. When `CoarsePager` is up, `samplingFor()` never returns those
pools.

### 5.4 Why this matters

* **A cascade is independently pageable.** The far field can be resident with zero LOD0 data —
  which is exactly how the world renders before anything near has streamed in.
* **Cost is O(1) per page**, not O(8) recursive. Filling a LOD7 page costs one kernel launch, not
  8⁷ child evaluations.
* **There is no bottom-up dependency to invalidate.** An edit does not have to walk a tree upward;
  it bumps a generation counter and every cascade re-derives itself lazily (§8).
* **The cost is consistency.** Cascade *L* and cascade *L+1* are two independent samplings of the
  same field, not filtered versions of each other, so they do not agree exactly at boundaries.
  That is the root cause of the seam behaviour in §7.

---

## 6. Question 5 — Does the baked mesh span the same box as its source density page?

**Yes — exactly the page's box, with a one-voxel sampling reach into the neighbour to close the
far faces. There is no sub-region sampling.**

### 6.1 The geometry

`extract_mc_cells_lod_kernel` ([render.cu:286](../../src/kernels/render.cu:286)) iterates
`lx, ly, lz ∈ [0, dim)` with `dim = 32` and forms

```
gx = ux·32 + lx      (ux = the unit's coordinate in *that cascade's* grid)
```

then samples the cube corners `gx…gx+1`, `gy…gy+1`, `gz…gz+1`. So:

> The production path is now `extract_mc_cells_batched_kernel`, which does exactly the above
> per block for every chunk in a wave, taking its cascade from a device-side sampling table
> rather than from kernel arguments. `extract_mc_cells_lod_kernel` is retained as the
> single-chunk form, and `MesherBatchTest` uses it as the oracle the batched pass is checked
> against. Nothing in this section's geometry differs between the two.

* every cell of the page is visited — the meshed volume is the full 32³ page box;
* the last cell (`lx = 31`) reaches voxel `32`, i.e. the **first voxel of the next page**, which is
  what makes a page's far face close against its neighbour instead of leaving a gap.

`mc_shell_generate_kernel` writes positions as raw `gx, gy, gz` floats — **cascade-local voxel
space** ([mc.cu:445](../../src/kernels/mc.cu:445)). The mapping to world happens once per LOD at
draw time:

```cpp
scale = voxelSizeX · 2^lod;   translate = worldMin;   // voxelRenderManager.cpp:1286
```

Therefore a cascade-*L* run occupies exactly `32·2^L` base voxels per axis — the same box as the
density page it was baked from, and the same box as `2^L` chunks.

### 6.2 The residency consequence

Because the mesher reads one voxel past its page, the bake must pin the neighbours.
`gatherResidencyNeighbourhood()` ([voxelBakePipeline.cpp:360](../../src/compute/svo/voxelBakePipeline.cpp:360))
requests and pins **eleven** units per job chunk: the 2×2×2 block at `+0/+1` on each axis (the
forward corners the cube reaches into) plus the three `−1` faces. All eleven are pinned in the
*unit* space of the cascade being baked, and released in `finish()`. A refusal anywhere rolls the
whole set back and re-queues the job (`m_arenaWasFull`).

### 6.3 Two caveats that complicate the clean answer

**(a) The record key is the anchor chunk, not the group.** `resolveUnit()` maps a job chunk to its
cascade-*L* group, but the resulting run is filed in `MeshResolution` under the **chunk's**
`macroIdx`. So `ResolutionRecord{macroIdx = M}.lod[3]` is a run whose geometry covers the whole
8×8×8-chunk group that `M` anchors, not just `M`. `buildCoarseDrawLists()` resolves this by
looking up `findGroupAnchorRecord(groupIndex, lod)` and emitting through `m_groupEmitted` so the
group is issued exactly once — asserted by `CoarseDrawTest.ACoarseBlockIsOnlyHonouredOnTheGroupAnchor`.
Reading a record's `lod[]` array without that translation will mislead you.

**(b) A run can be baked from a *coarser* field inside the correct box.** If the unit's own page is
pending, `getVoxelDensityPlugged()` substitutes an ancestor's voxels (§2.3). The box is unchanged;
the *content* is a coarser approximation. Such runs are flagged in `JobChunk::pluggedMask` →
`ResolutionRecord::fallbackMask` and drawn as draw-class `Fallback`, which the cascade debug view
tints separately. This is deliberate: a plugged mesh is preferable to a hole
(`MesherPlugTest.AResidentParentPlugsTheChunkAndTheGeometryStaysInsideIt`).

---

## 7. Question 6 — Overlap, Z-fighting, cracks

### 7.1 Overlap is prevented by *selection*, not by geometry

Every visible region resolves to exactly one run per frame. Two algorithms, chosen by whether
coarse cascades are live:

**Fine path** (`buildDrawLists`, no coarse cascades): each chunk picks the cascade whose ring
contains its distance, then `select()` walks coarser-then-finer for the first run that actually
exists. One chunk → one run. Overlap is structurally impossible.

**Coarse path** (`buildCoarseDrawLists`,
[meshResolution.cpp:300](../../src/compute/svo/meshResolution.cpp:300)) — two passes:

1. **Subdivision vote.** For each cascade *L* and each group, if *any* member chunk both *wants*
   finer than *L* and *has* a finer run, the group is marked `m_groupNeedsFiner[L]`.
2. **Coarsest-wins emit.** Each chunk walks cascades from coarsest to finest; the first group that
   is not marked "needs finer" **and** has a valid anchor run is emitted once
   (`m_groupEmitted`), and every chunk it covers is marked `covered` and skipped. Uncovered chunks
   fall back to their own per-chunk run.

The invariants are covered by `tests/suites/test_coarse_draw.cpp`:
`AGroupBlockIsIssuedOnceForTheWholeGroup`, `SixtyFourChunksSharingALod2BlockIssueOneDraw`,
`AGroupWithAFinerMemberIsSubdividedRatherThanOverdrawn`,
`AMemberThatWantsFinerButHasNoFineBlockDoesNotSubdivide`.

**So: no Z-fighting from double coverage in steady state.** Depth-fighting would require two runs
covering the same surface, and the emit pass forbids it.

The one intentional exception is the blend band below, where two LODs *are* submitted for the same
chunk — and there they are made mutually exclusive per pixel rather than per region.

### 7.2 LOD transition — dithered cross-fade, not stitching

In the fine path, when a chunk is within `lodBlendVoxels` (default **24 voxels**) of its ring edge
and both its own and the next-coarser run exist, it is pushed into `m_fadeOut[chosen]` **and**
`m_fadeIn[partner]`. `IndirectVoxelPass` submits the draw list in five groups — solid, fade-out,
fade-in — each with its own PSO and a push constant carrying the boundary distance and half-width.
`PSMainMesh` ([voxel_shell.hlsl:194](../../src/shaders/voxel_shell.hlsl:194)) then does:

```hlsl
const float fade      = saturate((d - (boundary - halfWidth)) / (2.0f * halfWidth));
const float threshold = BayerDither4x4((uint2) input.position.xy);
const bool  keep = (blendSide == 1u) ? (threshold >= fade) : (threshold < fade);
if (!keep) discard;
```

The two sides use **complementary predicates against the same threshold**, so every pixel in the
band is owned by exactly one LOD — stochastic transparency, resolved by TAA. No blending, no
depth-order dependence, no Z-fighting.

> **Live limitation.** `buildDrawLists()` takes an early return when `coarseGrid.any()` is true and
> sets `m_drawFadeOut[lod] = 0` for every cascade
> ([meshResolution.cpp:229](../../src/compute/svo/meshResolution.cpp:229)). **With coarse cascades
> enabled — the shipping configuration — the dither cross-fade is not applied.** Cascade
> transitions pop. The fade machinery, the PSOs and the shader path all still exist and are
> exercised by the fine path.

### 7.3 Cracks: what is guaranteed and what is not

**There are no skirts and no stitching anywhere in the tree.** (Verified by search;
"skirt"/"stitch" appear nowhere in `src/`.)

*Within one cascade*, the mesh is watertight, and it is watertight for a structural reason rather
than a repair pass: adjacent cells share corner samples, and a page's boundary cells read the
neighbour page's first voxel through the same `getVoxelDensityPlugged()` call, so two neighbouring
pages compute identical corner densities and therefore identical MC interpolants.
`MarchingCubesTopologyTest` asserts `openEdges == 0` and `nonManifoldEdges == 0` over a
multi-octave heightfield with subtracted caves. **This is exactly why the neighbour pins in §6.2
are not optional** — a bake that ran with an unpinned neighbour would sample a cleared or evicted
page and tear along that face.

*Between cascades*, there is no such guarantee. Cascade *L* and *L+1* are independent samplings
(§5.2), their vertices are unrelated, and a hairline crack along the group boundary plane is
possible wherever a coarse group abuts a subdivided one. The system does not repair this. What it
does instead:

| Mitigation | Effect |
|---|---|
| Group-level exclusivity (§7.1) | Confines every LOD boundary to a group plane, so seams are few and axis-aligned rather than scattered per chunk |
| The plug (§2.3) | A chunk with no density meshes from its ancestor rather than emitting a hole — trades a seam for a gap |
| Dither band (§7.2) | Hides the transition — **fine path only** |
| `DrawResolution::holeUnits` / proxy-box feedback | Reports uncovered regions so a crack is measurable rather than anecdotal |

`docs/virtualVoxelPaging/design.md` §R7 predicted the specific regression here: LOD cracks used to
read as shimmer because the LOD assignment changed every frame; with a cached, world-anchored
assignment they become *stable* visible seams. That prediction stands, and geometric seam repair
remains unimplemented — attempts at it (zero-pinning boundary vertices, re-baking seam bands) break
a tested vertex-count invariant and double LOD0 volume respectively.

---

## 8. Question 7 — What a procedural edit does to the caches

**Density: mutated in place, then written back. Geometry: invalidated and re-baked. Coarse
density: lazily refilled on a generation stamp.** Three different policies, one per cache, and the
difference is deliberate.

### 8.1 The edit itself — the density cache is actively modified

`RockModifierSystem::rebuildAndRestamp()` → `applyEditBatch()`
([rockModifierSystem.cpp:665](../../src/compute/svo/rockModifierSystem.cpp:665)) processes the
affected footprint in batches, and for each batch:

1. **`materialise()`** — forces every affected chunk resident and **pins** it
   (`DensityPager::makeResident(..., ResidencyMode::Forced)`), allocating pages where needed. If
   every slot is pinned by something else the edit stops and says so rather than half-applying.
2. **`fenceAgainstPageClears()` + `flushTableToGPU()`** — the table the kernels will read is
   current before anything writes.
3. **`restoreBaseField()`** — re-seeds the base field into those pages (terrain canvas heightmap
   seed, heightmap rebuild, or clear).
4. **`stampPlacementsInto()`** — stamps the CSG placements into the same pages.
5. **`DensityCompositor::compositeLayers()`** — blends any covering voxelized layers over the
   result.
6. **`regenerateMips()`** — refreshes the in-page mip chain.
7. **`markWritten(..., WriteSource::Procedural)`** on every pinned chunk.

Nothing here is a "dirty flag for later". The resident page's bytes are rewritten on the spot, and
the next frame samples the new field whether or not any encode has happened.

### 8.2 What `markWritten` sets in motion

`DensityArena::markWritten()` bumps the slot's `generation`, making `dirty() == (generation !=
encodedGeneration)` true. Then:

* If the slot is **irreproducible** (`edited || voxelized`) and dirty, `holdsOnlyCopy()` is true and
  `evictable()` returns false — **the arena physically cannot evict the only copy of user data**
  ([densityArena.h:223](../../src/compute/svo/densityArena.h:223)).
* `DensityPager::update()` then collects encode candidates **grouped by 4×4×4 sector** and
  encodes a whole sector per batch (`collectSectorEncodeCandidates` → `beginEncodeAsync`),
  debounced by `encodeDebounceTicks` (default 15) and rate-limited by `maxEncodesPerTick`.
* `storeEncoded()` files the result: a `Voxelized` sector goes to `SectorBitstreamStore` whole; a
  `Durable` (user-edit) batch is split back into per-chunk containers, put into the durable tier,
  and **the superseded L2 page is erased** (`m_sectorStore->erasePage(0, macroIdx)`) so the stale
  copy cannot be faulted back in.
* `WriteSource::Procedural` is only honoured as *reproducible* when a `Regenerator` is installed;
  without one, `markWritten` silently upgrades it to `UserEdit` so nothing becomes unrecoverable
  ([densityPager.cpp:465](../../src/compute/svo/densityPager.cpp:465)).

### 8.3 The geometry cache is invalidated, not patched

The edit's completion callback (`m_onChunksChanged`) reaches
`VoxelRenderManager::invalidateCachedChunks()` → `VoxelBakePipeline::invalidate()` →
`expandHalo()` per chunk ([voxelBakePipeline.cpp:170](../../src/compute/svo/voxelBakePipeline.cpp:170)):

* For the **`−1…0` neighbourhood** (8 chunks — the ones whose boundary cells read the edited page),
  bump `m_generation[macroIdx]`, OR the owed-LOD bits into `m_dirty[macroIdx]`, and call
  `MeshResolution::markStale()`.
* For each live coarse cascade, do the same to the `−1…0` neighbourhood **of the group**, keyed on
  the group's anchor chunk.

There is no attempt to patch vertices in place. What *is* carefully preserved is continuity of
display: `markStale` changes the record's state but leaves its runs drawable, so the old mesh keeps
rendering until a replacement is published. `finish()` publishes the new resolution, and only the
runs that `MeshResolution::publish()` reports as superseded are handed to
`PingPongMeshCache::invalidateMesh()` — with a guard against killing a handle that has already been
re-taken by the new run. A job whose chunk generation moved while it was in flight is discarded and
re-queued (`chunksSuperseded`).

The re-bake then goes through the ordinary pipeline: estimate (`mc_estimate_chunk_cost_kernel`) →
allocate scratch → extract cells → mesh → promote → publish. So the geometry answer is
**"invalidate and let the standard pipeline re-bake"** — but scheduled and budgeted, not lazy: a
dirty chunk is picked up by `selectScheduleOrder()` on the next tick within
`updateCpuBudgetMicros` (4 ms) and `maxMeshingDispatchesPerTick` (4), nearest-first, rather than
waiting for a page fault.

### 8.4 Coarse cascades — lazy refill on a generation stamp

Coarse pages are neither patched nor dropped. `CoarsePager` keeps a per-slot stamp
`m_slotFillGen[lod][slot]` and a global `m_fillGeneration`. When the CSG tree's version moves,
`setCsgTree()` → `invalidateFills()` bumps the global counter
([coarsePager.cpp:134](../../src/compute/svo/coarsePager.cpp:134)). Nothing else happens at edit
time. On the next `makeResident()`:

```
AlreadyResident && slotFillGen == fillGeneration  → hit, use it
AlreadyResident && slotFillGen != fillGeneration  → clear the page, decode-or-refill IN PLACE,
                                                    restamp, report Refilled
```

The page keeps its slot and its page index — only its contents are re-derived. Pages whose group
is served by a voxelized layer are stamped `kVoxelizedFillGen` and re-decoded from the layer's
sector store instead of re-evaluated.

### 8.5 The passive path, for contrast

A page fault that is *not* an edit resolves in this order
([densityPager.cpp:143](../../src/compute/svo/densityPager.cpp:143)):

```
acquire slot (evict LRU; forced mode may flush dirty slots to make room)
  → clear the page
  → decodeInto()      : durable bitstream for this chunk?
  → faultInSector()   : L2 sector containing it? (prefetches the sector's other pages)
  → m_regenerate()    : re-evaluate CSG + composite layers
  → else              : leave it cleared
then stamp the page table, announce meshability, flush the table
```

`ResidencyPurpose::BoundarySample` suppresses the meshability announcement so that a page faulted
in purely to close a neighbour's face does not itself get queued for meshing — the announcement is
deferred to `m_slotOwesAnnounce[slot]` and delivered only if the page is later requested for its
own sake.

### 8.6 Summary table

| Cache | On edit | Mechanism |
|---|---|---|
| Density pages (LOD0, resident) | **Actively rewritten in place** | force-resident + pin → restore base → stamp → composite → mip |
| Density bitstreams (L2 / durable) | **Write-back, debounced, batched by sector** | generation stamp → `collectSectorEncodeCandidates` → encode → put, erase superseded L2 page |
| Coarse cascade pages | **Lazy in-place refill** | global `fillGeneration` bump; per-slot stamp compared at next `makeResident` |
| Geometry runs | **Invalidated and re-baked** | `expandHalo` (2×2×2 + group halo) → `m_dirty` LOD mask → scheduled re-bake; old run draws until replaced |
| Mesh vertex pool | **Freed on publish, compacted lazily** | superseded runs → `invalidateMesh` → dead vertices → `compactAndSwap` at 35 % dead |

---

## 9. Where the code and the existing docs disagree

`docs/virtualVoxelPaging/design.md` §5 is a status table written before several phases landed.
At `f7de4f6` the following are **done** but still listed otherwise:

* **2c — per-chunk `ExecuteIndirect` draw path.** Listed "not started"; implemented in
  `IndirectVoxelPass` with five draw groups and per-class debug tinting.
* **4 — density arena + `SVO_PAGE_COMPRESSED`.** Listed "not started"; `DensityArena` and
  `DensityPager` are live, plus two sentinels the document never named (`FALLBACK`,
  `L2_AVAILABLE`).
* **5b — codec in.** Listed "not started"; `SectorEncoder`/`SectorDecoder` are wired through
  `DensityPager`, `CoarsePager` and `OfflineVoxelizer`, with a `RAW` format alongside `CA`.

`docs/packetStreaming/design.md` §7 has since been rewritten; at `f7de4f6` its "not yet consumed
by the density path" **held**, and at `d04448a` the picture is more specific:
`WaterfallBitstreamStore` **is** installed as the `TieredBitstreamStore`'s durable tier
([editorVoxelWorld.cpp:914](../../src/editor/editorVoxelWorld.cpp:914)), so the seam is wired —
but nothing calls `put` on it outside the test suite, so no density flows through it either way.
The density pipeline's live compressed tier is still `BitstreamArena` + `SectorBitstreamStore`.
§7's three *decoder* blockers are all gone: the decode takes page indices and a chunk mask, and
takes its stream as an argument.

Neither document describes the coarse cascade stack (§3, §5) or the group draw resolution (§7.1);
those postdate both.

---

## 10. Known open items

1. **No cross-fade with coarse cascades on** (§7.2) — and this is now a **decision, not a gap.**
   `extractRenderData` sets `blend.solidCount = blend.proceduralCount = drawList(lod).size()` and
   leaves `fadeOutCount` / `fadeInCount` at zero, so the two fade groups draw nothing
   ([voxelRenderManager.cpp:1996](../../src/compute/svo/voxelRenderManager.cpp:1996)). The
   top-down list is a *partition*: a unit is drawn at one cascade or at none, because
   cross-fading two cascades over one volume is exactly the overlap the traversal exists to make
   impossible. The dither machinery survives on the non-coarse path only.
2. **No geometric seam repair between cascades** (§7.3). Cracks at group boundaries are possible
   and stable rather than shimmering.
3. ~~**Static per-cascade page partition** (§4.1).~~ — **resolved at `57f21fe`.** One ledger over
   the whole pool, nothing reserved; a thrashing near cascade and an idle far one draw from the
   same free ring. See the rewritten §4.1.
4. **The GPU mesh indirection table is published but unread** (§2.4). Draw args are still built on
   the CPU each frame. *(Still open at `d04448a`.)*
5. **`fallbackMask` runs are boxes of coarser content** (§6.3b). Correct extent, approximate
   field — visible as a resolution discontinuity inside an otherwise fine region until the real
   page arrives.

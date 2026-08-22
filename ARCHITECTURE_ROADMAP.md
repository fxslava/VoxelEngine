# Architecture Roadmap

The clean-architecture migration: the laws the engine is being rebuilt around, what each
step guarantees once it lands, and what the next step is blocked on.

**This is a blueprint, not a changelog.** A step that has landed keeps one or two sentences
saying what it now guarantees. How it got there — the measurements, the bugs, the rejected
alternatives — belongs in the commit that made the change, not here.

---

## The governing rules

**1. The editor is an injector, never an allocator.**

A raw voxel edit may not fault a chunk in, may not evict anything, and may not change what
is resident. It reads density from wherever it lives, mutates a private scratch buffer, and
flags the affected chunks `Edited`; the pagers merge them on their own schedule. The edit
never reaches into the cache — the cache comes to collect. `ResidencyMode::Forced` is the
inverse of this rule and is being removed.

The cost of the inversion is designed for, not discovered: the edit must be durable in the
ABM's own store the moment it is flagged, and the visible result may lag the stroke. A
stroke that must appear immediately is a job for the mesh path, not for a pin.

**2. The render cache is strictly read-only.**

`DensityPager`, `UnifiedPagePool` and everything downstream are a mirror of the durable
store, never a source. Eviction is a pure drop — no write-backs. Editing and voxelization
write directly to the durable store and the cache finds out by fetching. Nothing is ever
evicted to make room for a chunk nobody asked for.

This severs eviction policy from data loss: an eviction bug is a cache miss and a pop-in, not
destroyed work.

The one concession to I/O amplification is `ReplaceInvisible`, the canonical pre-fetch policy:
when one I/O faults in a sector, the siblings it brought back for free may displace pages that
are **cold this frame** and never one that is visible. A chunk visible this frame was
requested this frame, so the invariant "unrequested never costs requested" holds exactly.

**3. The world is infinite and the camera is fast.**

No structure may be sized by the world. Residency is keyed by *chunk coordinate*, never by an
index into a finite grid.

**4. "Voxelization" and "baking" are different words for different things.**

| term | means | produces | owner |
|---|---|---|---|
| **VOXELIZATION** | converting a procedural layer / CSG into discrete stored voxels | density, at every cascade down to max depth, in one pass | `OfflineVoxelizer` |
| **BAKING** | generating mesh vertices from density | Marching Cubes triangles | `VoxelBakePipeline` |

Neither word may be used for the other. A voxelization pass writes *all* LODs — the coarse
levels are never re-derived at runtime for a voxelized layer.

**5. The chunk grid is uniform in the X-derived voxel size, on all three axes.**

`getVoxelSizeY()` and `getVoxelSizeZ()` describe the box the scene author typed. They are not
the grid the voxels sit in: every kernel that places density takes one `voxelSize` and uses X's
on all three axes, so chunk `cy` covers `32 * voxelSizeX` whatever the per-axis number says.

Any world-to-chunk conversion that divides by a per-axis size drifts from the kernel, and the
drift reaches a whole chunk row by mid-height. Nothing faults and no counter moves — the symptom
is geometry a row from where it was authored, plus holes at the row that was claimed and never
stored. Reach for the per-axis sizes only when the authored box is genuinely what is meant.

A cubic test world makes the three equal and hides the entire class of bug.

**6. Coarse density must be filtered, never point-sampled.**

Point-sampled CSG evaluation at a coarse step aliases, and at speed the aliasing crawls.
Every coarse page must be the result of a low-pass filter over the density it represents.

**7. Coarse-first allocation, fine-first eviction.**

| direction | order | what it protects |
|---|---|---|
| **allocation** | coarse first — LOD_max funds before LOD0 | the horizon is covered at *some* resolution before any of it is covered *well* |
| **eviction** | fine first — LOD0 goes before LOD1+ | detail is surrendered before coverage is |

High-detail LOD0 gets VRAM last and is evicted first; low-detail LOD2 gets it first and is
evicted last. The guarantee bought is 100% spatial horizon coverage: under pressure the world
goes blurry, never holey. A hole is a correctness failure, a coarse chunk is a quality one,
and the two are not tradeable.

One law over both currencies — density pages and mesh vertices. Neither the page coordinator
nor the mesh budget governor may be given a private ranking.

---

## Eviction order

> **Victim selection is a LOD-first radix sort.** Primary key: cascade, finest first — every
> lawful LOD0 candidate is exhausted before a single LOD1 page is examined. Secondary key
> within a cascade: visibility, invisible before visible.

Because the cascade is the outer key, a parent is sorted behind every one of its own children
and cannot be reached before them. **Leaf-before-parent is a property of the order.**

`residentChildren` is therefore **not** an eviction-blocking refcount. It has two narrow jobs:

- **In-flight transaction boundary.** Between "the chain inserted this ancestor" and "the
  child that asked for it finished decoding", the ancestor has no resident children yet and
  is a lawful victim of the very chain that created it. The order cannot close that window,
  because it covers candidates the scan *skips* rather than examines.
- **`releasePage()` refusing to orphan**, which is not a victim search and is ordered by
  nothing.

It is also what `validate()` checks the pyramid against. It is not a locking primitive and
must never acquire a second meaning.

Two rules stand alongside the order and neither is subsumed: the **directional rule**
(`victim.lod <= requestingLod`), which prevents the bake-evict loop and is re-checked after
the search as an assertion; and `residentChildren == 0`, per the above.

---

## Coarse density: analytic SDF integration

Coarse procedural pages are produced by **analytic volume integration** of the SDF over each
coarse voxel's box: exact coverage, O(1) per voxel, and nothing needs to be resident. That
removes the residency circularity in both directions — a voxelized layer decodes its own
cascade's sectors, a live procedural one integrates.

**The integral does not compose, so this is the leaf-primitive path and not the whole
answer.** Three filters, chosen per node rather than by one global switch:

- **Leaf SDF primitives** — closed-form volume integral over the coarse voxel box.
- **The heightfield substrate** (`CSG_OP_PUSH_CANVAS`) — sample the canvas from a MIP level
  matched to the cascade's step. This is the terrain for most of the world and has no closed
  form.
- **Noise** — band-limit per cascade, dropping octaves above the step.

Operators (`min`/`max` of two integrated primitives) are not themselves exactly integrable;
integrate per leaf and accept error at the seams. Anything a future node type adds falls back
to supersampling that node alone.

---

## Completed

| Component | Guarantee |
|---|---|
| `UnifiedPagePool` | One contiguous region of uniform 32 KiB pages behind every cascade. Zero external fragmentation by construction. |
| `CascadeBudgetCoordinator` | Sole owner of the `PageKey -> page` ledger: cascade-major victim order, transactional ancestor chains, the directional rule. Wired for LOD0. |
| `PingPongMeshCache` | The engine's only geometry store. Two linear buffers plus a frame scratch, compaction instead of a free list, handles stable across compaction, zero CUDA allocations at runtime. |
| `MeshResolution` | Draw resolution over any store: distance-banded LOD choice, coarsening fallback, parent plugs, cross-fade groups, hole accounting. Device-free, holds handles rather than offsets. |
| Single-tick bake | Estimate allocates nothing; Mesh reserves and writes in the same tick; the promotion and the completion event are ordered on one stream. |
| Cubes | Retired, enum value burned, and the shell purged from the store, the resolution layer, the draw pass, the command signature and the metrics. |
| Hard LOD priority | `planMeshBudget()` and `CascadeBudgetCoordinator::evictOne()` both sweep cascade-major — everything at cascade *l* is surrendered before anything at *l+1* is considered. |
| Geometry budget governor | Runs every tick, ahead of the bake's reservations. The mesh pool no longer refuses allocations under load. Gated on a non-empty visible set: an empty PageID readback means *no information*, never *nothing is visible*. |
| Deterministic unattended runs | `--headless` (implied by `--exit-after-frame`) follows a fixed three-waypoint camera route and pins the scene target to 1920x1080, so the dock layout cannot starve `PageIdFeedback` of tiles and stray input cannot move the eye. Two runs of one build see the same chunks at the same frames. |

**A record may not store an offset.** `compactAndSwap()` relocates every live block, so a
`firstVertex` captured at publish time is wrong the moment a compaction runs. A record stores
the handle; `IMeshRunSource::resolveRun()` resolves it at list-build time.

**Release order is part of the contract.** A segregated free list handed its blocks back in a
different order hands different offsets out afterwards.

**What is still dark is the coarse half.** `maxLod` is **1**, so the coordinator's ledger holds
LOD0 only and the strict pyramid, the cascade-major order and the ancestor chain are all inert
until `CoarsePager`'s ten arenas migrate. `CoarsePager` and every `VoxelLayerCache` keep the
built-in LRU; the layer caches keep it permanently.

**`MeshBlockAllocator` does not die with the geometry path.** `VramPacketManager` reuses it for
64-byte packet granules, and it keeps its suite.

---

## Next

### 1. Spatial hash page table

The dense global page table cannot exist for an infinite world. It is replaced by a GPU
`StructuredBuffer` holding only resident pages: `uint64` key (20 signed bits each of CX/CY/CZ
plus a 4-bit LOD), `uint32` value (`[20 bits page | 4 bits source LOD | 8 bits zero]`, so the
existing sentinels survive), two parallel arrays, open addressed with linear probing at load
factor 0.5. 32,768 resident pages costs 768 KiB.

- **The key must be stored, not just hashed.** A probe that cannot verify the full key returns
  another chunk's page on a collision — misplaced geometry with nothing connecting it to the
  cause. The 8 bytes are not optional.
- **Rebuild, do not mutate.** The table is a pure function of the coordinator's ledger, so it
  is rebuilt each frame with one kernel and an `atomicCAS` insert. That removes tombstones
  entirely and makes the table read-only for the later phases by construction.
- **Lookup is an ancestor walk**, not a pointer broadcast: probe `(cx, cy, cz, 0)`, on miss
  probe the parent, continue to maxLod. The strict pyramid guarantees termination. A sparse
  table has no empty descendant cells to broadcast into, and inserting an entry per covered
  descendant is catastrophic — one LOD6 page covers 262,144 LOD0 chunks.

### 2. Migrate the coarse cascades

Makes the pyramid and the cascade-major order load-bearing: `requestPage()` becomes a real
chain operation across eleven levels rather than a single-level grant.

**Cost:** ~14.3% ancestor overhead on the page budget for a dense resident subtree (the series
`1 + 1/8 + 1/64 + ... = 8/7`), plus a permanently resident root set.

### 3. Filtered coarse density

Per "Coarse density" above, per node: `csg_eval_chunk_kernel` takes the cascade's world step so
each node can filter itself. The voxelized branch is already correct — it reads data the
voxelization pass filtered.

### 4. Procedural bootstrap

**Screen-space `PageIdFeedback` only reports chunks that put a pixel on screen, and un-meshed
geometry draws no pixels** — so newly spawned procedural geometry requests nothing, is never
paged, and stays invisible forever. The loop cannot start itself.

A primer runs once at spawn: project the bounding box, pick the cascade at which the chunk
covers roughly 64 texels of the PageID buffer, request that key, evaluate density analytically,
bake, inject. From the next frame ordinary visibility dictatorship takes over.

- **This is the one sanctioned synchronous path and it must stay bounded.** It runs in phase 1,
  it allocates, and it can evict — so a spawn storm is a stall *and* a residency spike. Cap
  primers per tick and queue the overflow.
- **64 texels is a target, not a guarantee.** Clamp the computed cascade to the chain's range
  and log when the clamp fires; a primer that always clamps means the target is wrong for that
  content scale.

### 5. Sparse sub-chunk meshing

When the ancestor walk returns a coarser source than requested, generate a sparse vertex grid
at the source's native resolution, geometrically clamped into the requested region. **No
trilinear filtering** — a filtered fetch invents density between coarse samples and produces a
surface the coarse page's own refill will not reproduce.

**Blocked on:** seam stitching between a sparse sub-chunk and a native LOD0 neighbour, which is
unsolved. Zero-pinning breaks a tested vertex-count invariant and re-baking seams doubles LOD0
volume, so neither obvious fix is free.

---

## Paused — the Autonomous Brush Manager

`autonomousBrushManager.h` exists — the four-source fetch, the stroke lifecycle and the
`PingPongMeshCache` hand-off are designed. There is no `.cpp` and the header is in no source
list.

Order of work when it resumes: read path → mutate and inject → deferred persistence → purge
`ResidencyMode::Forced`.

**Two open questions, both still live:**

- **A coarse cascade page is a lookup, not a downsample.** Injecting an edit into a resident
  coarse page produces a value that cascade's own refill will not reproduce: the next
  `fillGroup()` re-evaluates a CSG stack that has never heard of the stroke, and the page
  silently reverts. Injecting into coarse pages without banking the coarse result to that
  cascade's sector store is a stroke that vanishes when the camera flies away and back.
- **A LOD0 lookup may return a coarser page** shared with up to 63 other chunks at LOD2, or
  262,143 at LOD6. Injecting through that pointer writes one chunk's edit into every chunk
  sharing the page. The ABM must inject only where the returned source LOD equals the level it
  asked for.

---

## Future steps

**Purge the read-only cache's write path.** `DensityArena`'s encode path, `edited`/`voxelized`
stickiness and `collectEncodeCandidates()` are dead weight for the render cache under rule 2.
Blocked on: nothing.

**Purge `smoothPool`.** It spans `engineConfig`'s `smoothPoolMB` and `smoothPoolFloorFor()`,
`VramBudgetManager`, `extractSmoothMesh()` and the draw pass's immediate-mode branch. Blocked
on: nothing.

**Break the ghost-neighbour cascade.** The mesher's backward residency neighbours are what
announce those chunks as having new density, which is what queues them to be meshed at all.
Coverage must not depend on a residency side effect, but the coupling is load-bearing until the
priming path announces those chunks deliberately.

**Temporal barriers.** Replace the per-chunk pin discipline on the edit path; the ABM holds no
pins, so what protects a page mid-injection is a frame ordering. Blocked on: the ABM's injection
point being a single known phase of the tick.

**Snapshot mechanism for the voxelizer.** The offline pass runs synchronously on private scratch
on a worker thread, and an edit landing mid-pass produces a container from before the stroke
that is written after it. A generation counter on the source density, checked at re-encode,
closes it. Blocked on: nothing.

**Feedback wire format.** `pageIdFeedback.h` packs a 28-bit macro index — a finite-grid index
that cannot address an infinite world. The feedback pass must send chunk coordinates or a hash
key. Blocked on: the hash table's key format, which it should share.

**Legacy test purges.** `workingSetLockTicks` and `lastSeenTick` are still live in
`DensityArena`, so the `test_density_arena.cpp` cases that assert them still cover running code.
Each list is executed in the same change that retires the mechanism it covers, and every retired
suite must have its `add_test()` entry removed in the same change — a `--gtest_filter` that no
longer matches a fixture leaves the suite dark rather than failing.

---

## Corrections to earlier assumptions

Recorded because acting on the original wording produces working code that is wrong.

- **The dense indirection texture was costed and rejected.** 146M cells across LOD0..LOD6 at 4
  bytes is 558 MiB, of which at most 0.03% can be non-empty. Superseded by the spatial hash
  table at 768 KiB.
- **L2 is host RAM, not VRAM.** `BitstreamArena` is a pooled host-memory blob store; a "direct
  fetch from L2" is a host-to-device upload of a container, then a decode.
- **There are four density sources, not three.** Durable store, L2 sector store, layer file,
  and — for a chunk never encoded at all — the CSG regenerator. A purely procedural chunk under
  the brush has no bitstream anywhere, and treating a `get()` miss as "empty" writes air where
  the terrain was.
- **Two different things are called "downsample".** The legacy per-chunk mip chain (32³→16³→8³,
  inside one macro chunk, refreshed after any density write) and the cascade chain (LOD1..LOD10
  over 2^lod-chunk groups) are different structures. Conflating them produces a chunk that is
  correct up close and wrong at distance.
- **A LOD0 page index also indexes the two legacy mip pools**, which are sized for `maxPages`.
  LOD0 therefore claims its whole block from the unified pool at bring-up, with a hard check at
  initialisation. This coupling dies with the legacy mips, not before.
- **The geometry governor's "self-manufactured backlog" was a measurement artefact.** The
  drawn set collapsing to `[L0:5 L1:28 L2:88]` was recorded on an unattended run whose camera
  had drifted off the terrain into empty space, rendering through a Viewport that had come up
  collapsed — so `PageIdFeedback` had almost no tiles to sample and nearly every chunk ranked
  invisible. With the route pinned and the target fixed at 1920x1080 the same ceiling holds the
  drawn set flat and takes mesh-pool allocation failures on `Big.scene` from 410 to 0. The
  policy was never the problem; the visible set it ranked against was.
- **A per-axis world-to-chunk conversion is still live in four places** — `svoScout::dispatch`,
  `collectPromotionBounds`, `VoxelBakePipeline::selectScheduleOrder` and
  `distanceSqToChunkCentre`. Each computes a chunk's world position from `getVoxelSizeY/Z` and
  so drifts from the kernels per rule 5. They are scheduling and streaming heuristics rather
  than placement, so the drift costs ranking accuracy rather than misplaced geometry — but they
  are the same defect and should be converted through `voxelizePageSpan()`.
- **`parentKeyOf()` is an arithmetic shift, not a divide.** A divide rounds toward zero, which
  folds geometry across the world axis: chunks -1 and -2 are siblings, -1 and 0 are not.

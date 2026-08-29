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

**`OfflineVoxelizer` is an injector under the same rule, with no exemption.** A voxelization
pass is an edit with a larger footprint and a longer clock, and every clause above binds it
unchanged: it may not fault a page in, may not pin, may not evict, and may not change what is
resident. It reads the CSG stack, evaluates into a **private scratch buffer it allocated
itself**, and hands the result to the durable store. The scratch is per-pass and per-stream —
`CsgEvaluator` holds one scratch buffer and is safe for exactly one stream, so a pass that runs
concurrently with another owns its own evaluator, its own encoder and its own stream or it does
not run at all.

The two are one mechanism at two time scales. Anything the ABM may not do to the cache,
the voxelizer may not do either; anything the voxelizer must do to stay off the cache — private
scratch, its own stream, a durable write, a later fetch — the ABM does too.

**2. The render cache is strictly read-only.**

`DensityPager`, `UnifiedPagePool` and everything downstream are a mirror of the durable
store, never a source. Eviction is a pure drop — no write-backs. Editing and voxelization
write directly to the durable store and the cache finds out by fetching. Nothing is ever
evicted to make room for a chunk nobody asked for.

This severs eviction policy from data loss: an eviction bug is a cache miss and a pop-in, not
destroyed work.

The one concession to I/O amplification is the pre-fetch policy: when one I/O faults in a
sector, the siblings it brought back for free may displace pages that are **cold this frame** and
never one that is visible. A chunk visible this frame was requested this frame, so the invariant
"unrequested never costs requested" holds exactly. Under the four-phase pipeline this stops being
a `RequestMode` on a demand-driven call and becomes a matching rule: prefetched siblings enter the
addition queue behind everything visible, and may only be matched against eviction-queue entries
that are cold this frame.

**The voxelizer writes to the durable store and to nothing else.** It never touches, locks,
invalidates or refills a page in `DensityPager`, `UnifiedPagePool` or any `VoxelLayerCache`.
There is no "invalidate the region I just baked" step and there must never be one: the cache is
a mirror, so the only lawful way for a voxelized region to become visible is for the streamer to
fetch it. The one main-thread act at completion is **publication, not mutation** —
`stampLayerTopology()` marks the page keys `SVO_PAGE_L2_AVAILABLE` so a later fault knows there
is something to fetch. Stamping a key is metadata about the durable store; writing density into
a resident page is not, and is forbidden.

**Storage mode is the caller's, not a global's.** `VoxelStorageMode` carries a compressed path,
a `Raw` (raw dense, uncompressed) path and `Inherit`. Raw is a first-class request option — for
authoring iteration, for codec bisection, and for content the codec cannot round-trip — and is
selectable per pass from the request and the UI. `Inherit` resolves against the voxelizer's own
`setCompressionEnabled()`, never against the process-wide `sectorCodecBypassed()` debug switch:
a deliberate authoring choice must not be indistinguishable from a debug flag left on. The
resolved mode travels with the result, so what a `.voxel` sidecar holds is answerable without
re-reading a global that may have changed since.

**A durable write must not be a whole-layer transaction held in RAM.** Accumulating every
encoded sector in an `OfflineVoxelizeResult` and installing them on the main thread at the end
makes peak host memory proportional to the layer and puts an unbounded install loop inside one
frame. Sectors are handed over as they are produced.

**3. The world is infinite and the camera is fast.**

No structure may be sized by the world. Residency is keyed by *chunk coordinate*, never by an
index into a finite grid.

**4. "Voxelization" and "baking" are different words for different things.**

| term | means | produces | owner |
|---|---|---|---|
| **VOXELIZATION** | converting a procedural layer / CSG into discrete stored voxels | density, at every cascade down to max depth, in one pass | `OfflineVoxelizer` |
| **BAKING** | generating mesh vertices from density | Marching Cubes triangles | `VirtualGeometryManager` |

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

**8. No heavy task may run inside the render loop.**

Voxelization, brush persistence, sector encoding, layer save/load and every future long pass run
on a worker thread. The main thread's whole involvement is three bounded acts per frame: start the
task, sample its progress, and consume its finished result. If a frame can be made longer by how
much work was asked for, the work is in the wrong place. The contract that makes this checkable
is below.

**9. The frame is four phases, and every mutation names one.**

Residency, geometry and the page tables change in exactly one phase of the tick, and nothing
reads what that phase writes. Reading and writing are separated in time rather than guarded by a
lock, so there is no pin, no refcount, no epoch and no quarantine fence: a use-after-free on a
cache page is not defended against, it is unrepresentable. Code that wants to mutate the cache
outside its phase is wrong about which phase it belongs to, and the fix is never a lock.

What this costs is that the decision must be made in advance and in full. What enters the cache,
what leaves it and how much of it is meshed are all settled before a byte moves. Work that cannot
be sized ahead of the frame it runs in cannot be scheduled by this pipeline at all.

---

## The Virtual Geometry Pipeline

`VirtualGeometryManager` owns the tick. `DensityArena`, `CascadeBudgetCoordinator`,
`UnifiedPagePool` and `PingPongMeshCache` are passive buffers it drives; none of them chooses a
victim, faults anything in, or decides when to compact.

**Phase 1 — visibility and queue generation.** The visible set arrives from PageID feedback and
from the vista's shells. Two queues are built from it and the ledger, and nothing is mutated:

- the **addition queue** — visible and not resident — radix-sorted coarse-to-fine, so an ancestor
  is always requested ahead of its children;
- the **eviction queue** — resident and not needed — radix-sorted fine-to-coarse and filtered by
  `residentChildren == 0`, so the pyramid survives the frame.

The needed set is not just the visible set. Every page the frame's own work depends on — the
boundary neighbourhood a mesh dispatch samples, the ancestor chain an addition implies — is a
member of it, which is how the pin's job gets done without a pin: protection is a
queue-construction filter, evaluated once, rather than a refcount held across time.

**Phase 2 — queue matching, and the only place a budget is spent.** The two queues are zipped 1:1
into a list of *overwrite physical slot X with chunk Y* operations. The zip is linear and takes
`min(additions, evictions + free slots, mesh budget this frame)` — the mesh budget is the binding
term, so **a chunk enters the density cache only if there is room to mesh it in the same frame**.
Density residency and geometry residency are one decision about one batch and cannot drift apart.

**Phase 3 — the synchronisation barrier.** The operations are applied to the ledger and the page
tables. No geometry is drawn and no page table is read while it runs. The barrier is bought with
**double-buffered page tables**, not with a stall: the fine table and all eleven coarse tables
flip as one atomic set at the phase boundary, readers hold the active set for a whole frame, and
reader and writer never address the same allocation. A `LodSampling` is resolved from the active
set within a phase and never cached across a flip — a stale device pointer carried over a flip
reads the buffer being written, which is the exact failure the barrier exists to make impossible.

**Phase 4 — meshing and unconditional compaction.** The batch chosen in Phase 2 is generated and
meshed into the head of the write buffer, the surviving geometry is compacted into its tail, and
the buffers swap. Compaction runs **every frame, with no dead-fraction threshold and no deferred
swap**: a GPU prefix scan over an alive-flag buffer costs a fraction of a millisecond, and a
conditional compaction is a scheduling variable that has to be reasoned about on every frame it
does not run. `algo::exclusiveScan` produces the survivors' new offsets, so the indirection table
is rebuilt from the same prefix sums that moved the vertices rather than from host-side
bookkeeping.

The SVO flip and the buffer swap land at the same phase boundary. The renderer sees a matched
page-table-and-geometry pair or the previous one, never a mixture.

### What the pipeline retires

| mechanism | why it is gone |
|---|---|
| `pin()` / `unpin()` / `pinCount()` | Phase 3 is the mutual exclusion, and Phase 1's needed set is what keeps a page the frame depends on out of the eviction queue. |
| `takeFreeSlot`, `findEvictionVictim`, the arena LRU | Victims are chosen once per frame by a radix sort over the whole candidate set, never searched for per allocation. |
| `AllocationTransaction`, `unwind()`, `m_inFlight`, `RequestMode`, `PageGrant` | A transaction exists to roll back a partial demand-driven chain. Phase 2 commits a complete batch or none of it. |
| Generation counters and epochs | Two of the three tracked a write-back gap that no longer exists; the third was a per-job dedupe stamp. |
| The multi-tick `BakeJob` state machine | Estimate and mesh are one in-frame dispatch chain on one stream, so nothing can supersede a batch mid-flight. |

Pins survive in exactly one place. `RamStagingCache` guards host packets against
`PacketIoThreadPool` worker threads, which no GPU frame boundary has authority over.

### The cache holds no truth

Rule 2 already said the render cache is a mirror. Write-through is what makes that true of the
*edit* path as well, and it is what lets the generation counters die without losing data.

**An edit is durable before it is visible.** A stroke writes into a durable `VoxelLayer`
bitstream synchronously and then invalidates. It never mutates a resident page and waits for a
debounced encoder to catch up, so `Slot::generation != encodedGeneration` — which existed only to
name the window between those two events — has nothing left to measure. The encode path,
`SlotState::Encoding`, `WriteSource`, and the `edited` / `voxelized` / `irreproducible` /
`holdsOnlyCopy` stickiness are retired with it.

**A cache slot is pure derived output.** Losing one costs a re-evaluation and nothing else. That
is what makes eviction policy uninteresting: there is no slot that must not be dropped, so there
is nothing for a pin to protect.

**Invalidation is global or it is not invalidation.** One call marks a chunk dead in the density
page table, the L2 sector record, `PingPongMeshCache` and the `MeshResolution` record, in the same
act. A chunk is valid everywhere or nowhere. Per-tier staleness is not a state the engine can be
in, so there is no reconciliation step and nothing to keep in sync.

**`VoxelGenerationSource` is the only thing that writes density.** Given a chunk key it walks the
source systems in composite order — CSG tree, durable layers, procedural terrain — and produces
that chunk from scratch. Regeneration after an invalidation is the ordinary path, not a recovery
path. It runs on the manager's stream one evaluation at a time, because `CsgEvaluator` holds one
scratch buffer and is safe for exactly one stream.

---

## The async contract

**The main thread and the worker share exactly two things: a progress cell and a result
hand-off.** `core::AsyncProgress` is that cell — a lock-free `std::atomic<float>` fraction, an
atomic state (`Idle`/`Running`/`Succeeded`/`Failed`), and a short mutex-guarded status string.
The render thread samples it every frame and must never wait on a worker to publish it, which is
what the `is_always_lock_free` assertion in that header exists to hold. A worker publishes with
release, the UI reads with acquire, and nothing else crosses the boundary.

- **Progress is reported in the unit it is measured in.** A total counted in pages and a
  denominator advanced in sectors do not describe the same quantity; the bar then hits 100% early,
  or clamps and sits there, and the operator cannot tell a slow pass from a hung one. `beginPhase`
  exists so a multi-cascade pass reports "cascade 4 of 11, 60% through it" rather than one
  undifferentiated fraction.
- **Progress must move at a human interval.** A counter advanced once per cascade is not progress
  on a pass that spends minutes inside one. Anything measured in tens of seconds publishes
  sub-phase fractions.
- **Cancellation is cooperative and its point is named.** The worker polls one atomic at a
  boundary where abandoning costs nothing — between sectors — and the UI's Cancel is a request,
  never a kill. A cancelled pass leaves the durable store exactly as it found it.
- **Completion is drained on the main thread, in bounded slices.** A result that arrives while the
  scene has moved on — the layer deleted, the request superseded, the editor shutting down — is
  discarded, not applied. Publication work proportional to the result's size (installing sectors,
  stamping topology) is spread across frames, because "the worker was async" buys nothing if the
  frame that consumes it takes a second.
- **A modal that spins is not progress.** The viewport keeps rendering, the camera keeps moving,
  and the rest of the editor stays live while a pass runs. The one thing the UI may refuse is a
  second pass against the same single-stream resource.

**Progress state is owned by the task, not by the panel.** A panel that caches a fraction into its
own member has two sources of truth the moment the task restarts. Panels read
`AsyncProgress` through the owning service every frame and hold nothing.

---

## Eviction order

> **Victim selection is a LOD-first radix sort.** Primary key: cascade, finest first — every
> lawful LOD0 candidate is exhausted before a single LOD1 page is examined. Secondary key
> within a cascade: visibility, invisible before visible.

Because the cascade is the outer key, a parent is sorted behind every one of its own children
and cannot be reached before them. **Leaf-before-parent is a property of the order.**

Under the four-phase pipeline this order is how the eviction **queue** is built in Phase 1, not
how a scan finds a victim on demand. It runs once per frame over the whole candidate set.

### Strict queue exclusivity

> **The two Phase 1 queues are mutually exclusive. A chunk appears in at most one of them, and
> there is zero overlap.**

- The **addition queue** holds only real addition candidates: **`Visible && NOT Resident`**.
- The **eviction queue** holds only real eviction candidates: **`Resident && NOT Needed`** — and,
  by the filter below, not a parent with resident children.
- A chunk that is **Resident and still Needed** enters **neither** queue. It is not added, it is
  not evicted, and no operation names it. It simply stays in the cache.

This is what makes Phase 2's matching safe to be blind. The zip pairs the *i*-th addition with the
*i*-th victim without inspecting either, so it cannot check that a victim is not also the thing
somebody is asking for — the exclusivity is what guarantees it never is. A chunk present in both
queues would be evicted and re-added in the same frame, spending a mesh budget slot to arrive at
the state it was already in; worse, Phase 4's dispatch would sample a page Phase 3 had just handed
to another owner.

It also removes the need for any "is this still wanted?" test later in the frame. Need is decided
once, in Phase 1, against one visible set, and the batch is downstream of that decision.

`residentChildren` is therefore **not** an eviction-blocking refcount. It has two narrow jobs:

- **The Phase 1 queue filter.** A page with resident children is not a candidate and never enters
  the eviction queue, which is what carries the pyramid across a frame. The sort *orders*
  candidates; it does not by itself protect a parent.
- **`releasePage()` refusing to orphan**, which is not a victim search and is ordered by
  nothing.

It is also what `validate()` checks the pyramid against. It is not a locking primitive and
must never acquire a second meaning.

The **directional rule** (`victim.lod <= requestingLod`) does **not** cross into the geometry
frame. It was a test inside an on-demand victim search, and the loop it guarded against cannot form
once Phase 1 excludes everything the frame needs from the eviction queue. Over a matched batch it is
not even true: the zip is blind and linear, so a long batch pairs fine additions against coarse
victims at its tail — fine detail funding coarse horizon coverage, which is the eviction order
working as intended. Nothing asserts it over a batch, and nothing should. It remains live inside
`CascadeBudgetCoordinator` for the density page ledger, which still searches for a victim on
demand.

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
| `CascadeBudgetCoordinator` | Sole owner of the `PageKey -> page` ledger, and passive: it applies the operations it is handed and searches for nothing. Refuses an orphan. **Wired for all eleven cascades** — built with `maxLod = SVO_MAX_LODS`, `DensityPager` registers cascade 0 and `CoarsePager` registers the rest. |
| Density victim selection | `GlobalPageManager::planResidency()` is the only place a density victim is chosen, over the geometry frame's own sorted queues in `virtualGeometryFrame.{h,cpp}`. There are **no per-cascade ceilings**: `zipDensity` takes a victim when the pool has no free page and for no other reason, exactly as the geometry zip does. |
| Double-buffered page tables | The fine table and the eleven coarse tables have two device buffers each. Writes land on the back; Phase 3 flips. 1.43 MiB more VRAM on the editor world. |
| `PingPongMeshCache` | The engine's only geometry store. Two linear buffers plus a frame scratch, compaction instead of a free list, handles stable across compaction, zero CUDA allocations at runtime. |
| `MeshResolution` | Draw resolution over any store: distance-banded LOD choice, coarsening fallback, parent plugs, cross-fade groups, hole accounting. Device-free, holds handles rather than offsets. |
| Single-tick bake | Estimate allocates nothing; Mesh reserves and writes in the same tick; the promotion and the completion event are ordered on one stream. |
| Cubes | Retired, enum value burned, and the shell purged from the store, the resolution layer, the draw pass, the command signature and the metrics. |
| Hard LOD priority | `planMeshBudget()` and `CascadeBudgetCoordinator::evictOne()` both sweep cascade-major — everything at cascade *l* is surrendered before anything at *l+1* is considered. |
| Geometry budget governor | Runs every tick, ahead of the bake's reservations. The mesh pool no longer refuses allocations under load. Gated on a non-empty visible set: an empty PageID readback means *no information*, never *nothing is visible*. |
| Deterministic unattended runs | `--headless` (implied by `--exit-after-frame`) follows a fixed three-waypoint camera route and pins the scene target to 1920x1080, so the dock layout cannot starve `PageIdFeedback` of tiles and stray input cannot move the eye. Two runs of one build see the same chunks at the same frames. |

**Two of these guarantees have since been superseded rather than extended.**
`CascadeBudgetCoordinator`'s transactional ancestor chain and the single-tick bake's
estimate/mesh split are both replaced by the four-phase pipeline. They are recorded here as what
the code guarantees today, not as what it guarantees after the migration.

`PingPongMeshCache`'s threshold-driven compaction was the third, and that supersession has
**landed**: `compactAndSwap()` runs unconditionally every frame, with no dead-fraction threshold
and no deferred swap, and the buffers swap even when there was nothing to move. A conditional
compaction is a scheduling variable that has to be reasoned about on every frame it does not run;
a scan over a few thousand blocks is not.

**A record may not store an offset.** `compactAndSwap()` relocates every live block, so a
`firstVertex` captured at publish time is wrong the moment a compaction runs. A record stores
the handle; `IMeshRunSource::resolveRun()` resolves it at list-build time.

**Release order is part of the contract.** A segregated free list handed its blocks back in a
different order hands different offsets out afterwards.

**A pager that owns its ledger spans only the cascade it registers — and in the wired engine none
of them does.** `SimulationEngine` builds one `GlobalPageManager` at `maxLod = SVO_MAX_LODS` and
injects it into both pagers before either initialises, so every cascade shares one ledger and one
ranking. `DensityPager::m_ownedPages` — a private manager at `maxLod = 1`, where a LOD0 page is a
root and implies no ancestor chain to fund — survives only as the fallback for a pager constructed
without an injected manager, which is the shape the unit tests use.

`CoarsePager` keeps **no** LRU of its own: it holds no `DensityArena` at all and allocates
nothing, reading `pageOf(key)` and reporting `ArenaFull` when the shared ledger has no page for
it. The only built-in LRU left is `VoxelLayerCache`'s round-robin, and that one is permanent —
a layer slot holds decoded pages nothing outside the class can name, so there is no global ledger
to plan it against.

**`MeshBlockAllocator` does not die with the geometry path.** `VramPacketManager` reuses it for
64-byte packet granules, and it keeps its suite.

---

## Active — the four-phase migration

Ordered by dependency. The write-through conversion is the long pole: every later stage assumes a
cache slot holds nothing that is not reproducible from a source system.

0. **Contract tests.** *Landed.* `virtualGeometryFrame.{h,cpp}` holds the device-free phase
   core — the two queue builders, the 1:1 zip and a `VirtualGeometryFrame` that drives phases 3
   and 4 through a sink — and `test_virtual_geometry_frame.cpp` holds it to the ordering laws
   against fakes. The directional rule is **not** a property of the zip and is not carried into the
   geometry frame at all — see *Eviction order* above.
1. **`VoxelGenerationSource` and write-through.** *Landed.* The composite order moved out of
   `DensityCompositor::regenerate()` into `voxelGenerationSource.{h,cpp}`, which is now the only
   thing that produces density for a page and refuses a nested evaluation. `DensityArena` lost the
   encode path, both generation fields and the `edited`/`voxelized`/`dirty`/`holdsOnlyCopy`
   stickiness; `DensityPager` lost `markWritten`, the debounced async encoder, `flushAllDirty` and
   `flushDirtyForSpace`, and gained `writeDurableChunk()` — one synchronous encode into the durable
   store — and `invalidateChunk()`. `chunkInvalidation.{h,cpp}` fans one invalidation out to the
   density page table, the L2 sector record, `PingPongMeshCache` and the `MeshResolution` record,
   and the CSG edit path routes through it. That closes a live bug: an edited chunk with a banked
   bitstream used to come back pre-edit on its next refault.
2. **`VirtualGeometryManager`, Phases 1 and 2.** *Landed.* `VoxelBakePipeline` is deleted, and the
   multi-tick `BakeJob` state machine, the job-slot array and the per-tick dispatch cap went with
   it. The device-free core moved to `virtualGeometryFrame.{h,cpp}` — laws — and
   `virtualGeometryManager.{h,cpp}` is the machine that drives it: the ledger over `MeshResolution`
   and the sink over `PingPongMeshCache`, one batch per frame.
   - **Need is derived, not accumulated.** Phase 1 builds the needed set from the page-ID feedback
     (visible chunk *and cascade*) plus a request set that edits and density faults add to. There
     is no owed-LOD mask and no generation counter: an invalidation makes a record non-resident,
     and Phase 1 re-derives the work from that. A chunk leaves the request set when every live
     cascade of it is resident or has meshed to nothing.
   - **Estimate and mesh are one in-frame chain.** The tick dispatches the estimate, waits on its
     event, reserves, extracts, meshes, promotes and publishes — so nothing can supersede a batch
     mid-flight and the neighbour pins live and die inside the tick that took them. The wait is the
     price of reserving against a measured vertex count; stage 4's size-class reservation is what
     removes it, and it is measured as `estimateWaitMicros`.
   - **Eviction is demand-driven.** With nothing visible every resident page is an eviction
     *candidate*, and none of them are evicted: the zip only takes a victim to fund an addition.
   - Retired with their mechanisms: the tests for job queue depth, the per-tick stage-advance cap,
     the in-flight query, and the near-field scheduling tier. What replaced the last of those is
     the order the queue already guarantees — nearest first inside a cascade.
3. **Phase 3.** *Landed.* `SvoManager` double-buffers the fine table and the eleven coarse
   tables, and `CascadeBudgetCoordinator` is a passive ledger.
   - **The tables flip, they do not trickle.** Writes go to the back buffer; `flipPageTables()`
     publishes it and is called from the frame's Phase 3, so a cascade's kernels read a table
     that cannot change under them. A caller outside the frame that needs its write on the
     device now publishes it itself. Measured VRAM: the fine table is 1,310,720 B and the ten
     live coarse tables are 188,000 B, so **1,498,720 B per buffer and 2,997,440 B (2.859 MiB)
     for the pair** — the double buffer costs **+1.43 MiB** on this world, against a 130 MiB
     page pool. The pinned host mirror is not doubled.
   - **The ledger no longer looks for anything.** `applyOperations()` is the only mutation:
     revoke the victim it was handed, then take a page for the addition, in the order it was
     handed them. It refuses an orphan rather than completing an ancestor chain itself, so the
     chain is the plan's shape and not a recursion inside the ledger.
   - **A victim is chosen in exactly one place.** A density plan builds its two queues with the
     geometry frame's own `buildAdditionQueue` / `buildEvictionQueue` / `sortEvictionQueue`, so
     density pages and mesh vertices obey one law. The owner veto (a pinned page) is filtered
     out when the queue is built, not discovered when the revoke fails. *Stage 3b moved this
     out of `PageResidencyPlanner` into `GlobalPageManager::planResidency()` and deleted the
     last difference between the two zips — see below.*
   - **Deleted with the search:** `DensityArena::findFreeSlot`, `findEvictionVictim`,
     `takeFreeSlot`, the LRU list and its links, `hasEvictableSlot`, the working-set lock and
     its counters; `CascadeBudgetCoordinator::requestPage`, `acquireOrEvict`, `ensureResident`,
     `findVictim`, `evictOne`, `unwind`, `acquireOpportunistic`, `isImmune`, the in-flight and
     transaction-protected lists, `AllocationTransaction`, `RequestMode`, `PageGrant`,
     `EvictedPage`, `ruthlessEviction` and `opportunisticReserve`. `SvoManager`'s
     `flushUpdatesToGPU` and its device update queue went too: every push into it was already
     paired with a host-table write, and nothing outside the class called it.
   - **The arena is a binding table.** It maps chunk to slot, counts pins, and takes the slot
     its policy hands it — including one past its configured count, because a slot index is a
     pool page index and the pool is global. `VoxelLayerCache` keeps a round-robin of its own,
     in its own file, permanently: a layer slot holds pages no global ledger can name.
   - **Prefetched siblings may only land in headroom.** With the opportunistic request mode
     gone, the sector prefetch asks `hasHeadroom()` first and skips the sibling otherwise, which
     is what keeps an unrequested page from costing a requested one.
3b. **The purge, and Phase 1 prediction.** *Landed.* On-demand, CPU-side cache allocation is
   gone from the frame. `PageResidencyPlanner` is deleted as a class; its two queue builders and
   its zip live beside the geometry ones in `virtualGeometryFrame.{h,cpp}`, and
   `GlobalPageManager::planResidency()` is the whole of what is left. `acquireFor()` and
   `acquirePageFor()` — the single-key, allocate-on-the-spot path — are deleted outright.
   - **Per-cascade quotas are eradicated.** `CascadeBudgetConfig::maxPagesPerCascade`,
     `overQuota()`, `quotaRefusals`, `GlobalPageManager::quotaOf()` and the ten
     `coarsePagesLodN` settings are gone; `hasHeadroom()` lost its cascade argument.
     `engineConfig` names one number, `coarseCascades`, which says how many cascades are
     live and nothing about how much any of them may hold. **What protects the coarse
     horizon is the addition queue's coarse-first sort, and nothing else.** A consequence
     worth stating: page pressure is now a property of the pool alone, so a test that wants
     to exercise eviction shrinks the pool — there is no other knob.
   - **Two ways into the addition queue, and the request set is gone.** `m_requested`,
     `requestUnit()` and `isChunkQueued()` are deleted. `expandHalo()` still touches the
     eight-chunk negative neighbourhood, but it *invalidates* it — `markStale` plus
     `forgetEmptyPairs` — and asks for nothing. `invalidateAll()` marks the world stale
     rather than stamping the world into a queue. The raymarcher's `requestUnit` injection
     from `editorVoxelWorld.cpp` is removed, as is the density-fault priming in
     `VoxelRenderManager::primeCacheFromNewDensity()`, which now only invalidates.
   - **The frame predicts its own density.** `buildDensityNeeded()` runs in Phase 1 over the
     first `maxChunksPerBatch` addition candidates, deriving the eleven-unit boundary
     neighbourhood each mesh dispatch will sample; Phase 3 grants that set in one
     `planResidency()` call before it builds the batch. `acquireResidency()` is now
     `fillResidency()` and cannot allocate: it fills a page the plan already granted or
     declines the chunk.
   - **Pins are gone from the geometry path.** `m_pinnedUnits`, `m_pinnedLod`,
     `releaseAllPins()` and the per-batch residency stamp are deleted. What keeps the
     boundary neighbourhood alive is that Phase 1 named it, so `buildEvictionQueue` filters
     it out — protection is a queue-construction filter, exactly as rule 9 says.
   - **A `BoundarySample` may not allocate in any mode.** `CoordinatorResidency` refuses one
     that the plan did not name and counts it as `unpredicted`. Every other caller may still
     obtain a page, through `planResidency` rather than a bespoke acquire, and each one is
     counted as `onDemandGrants`.
   - **What this does not finish.** Two call sites still insert density on demand:
     `rockModifierSystem.cpp` faults pages in to write an edit into, and `voxelStreamer.cpp`
     faults the visible radius in. Both are banned by the pull-only rule and both need
     somewhere else to write first. Measured on `Untitled.scene`: **3,028 on-demand grants
     against 0 refused boundary samples**, so the frame is clean and the remainder is
     entirely those two. Stage 3c closes the first; the second is specified below.

3c. **The rock modifier is inverted.** *Landed.* `RockModifierSystem` is procedural geometry
   and no longer writes any. In a paged world `rebuildAndRestamp()` delegates to
   `publishEdit()`, which does three things and nothing else: stamp every affected chunk
   `SVO_PAGE_COMPRESSED` through `stampPageTopology()` — which refuses to overwrite a live
   page, so it only ever promotes `EMPTY`/`FALLBACK` — publish the table, and invalidate.
   `materialise()`'s pager branch, the edit pins, `releasePins()` and `m_pinned` are deleted.
   - **Marking the chunk non-empty is what closes the feedback loop.** An edit into empty space
     leaves no geometry for the rasteriser to report, so `COMPRESSED` is how the chunk
     becomes a hole that the proxy-box feedback can see and ask about.
   - **`VoxelGenerationSource` was already the reader.** `generate()` calls
     `RockModifierSystem::regenerateChunk()`, which stamps into a page it is *handed* and
     allocates nothing. The inversion is therefore a deletion on the write side, not new
     machinery on the read side.
   - **An edit is invisible until something pulls it.** That is the point, and it is what
     the tests now assert: `pagedSolidAt()` (a direct page-table read) is the wrong probe
     and `solidViaPager()` (a pull) is the right one.

3d. **The streamer gets a private pool.** *Deferred — specified, not implemented.*
   `voxelStreamer.cpp` still faults streamed chunks into the main density cache
   (`makeResident`, `ResidencyMode::NonBlocking`), which is the last on-demand inserter and
   the whole of the remaining `onDemandGrants`. The rule it must obey:
   1. **Its own private pool.** Streamed chunks land in a pool the streamer owns, never in
      the density cache the frame plans over. The unpacking pipeline is already its own; the
      storage must be too, or the frame's Phase 1 plan is competing with a producer it
      cannot see.
   2. **Mark occupied chunks in the SVO tables.** Same act as the rock modifier's:
      `stampPageTopology(..., SVO_PAGE_COMPRESSED)` so a streamed-in region reads as
      non-empty and becomes something the puller can ask for.
   3. **`VoxelGenerationSource` queries the streamer.** When a pull reaches a chunk the
      streamer holds, the generation source fetches it from the streamer's pool rather than
      the streamer pushing it into the cache — the same inversion the rock modifier just
      took.

   Until this lands, `CoordinatorResidencyStats::onDemandGrants` is non-zero by design and
   is the number that measures the debt.

3e. **The vista, and the second way in.** *Landed — but the SHAPE it used is superseded;
   see stage 7.* `vistaManager.{h,cpp}` is the baseline geometry provider and the only pull
   that is not PageID feedback. It is device-free and held to its laws by
   `test_vista_manager.cpp`.
   - **A clipmap, not a frustum.** `update()` takes a position and nothing else. There is
     no orientation to pass, so a camera that snaps 180 degrees lands on geometry that was
     already baked: the shells surround it. Measured: **76 rebuilds against 765 ticks held
     still** over a 900-frame route. This part survived the pivot unchanged.
   - ~~**Radius 4 units at every cascade**, and **the hole is the radius the finer cascades
     ACHIEVED**.~~ Both are gone. Spherical shells cannot nest exactly on a cubic lattice
     and the seam leaked; the arithmetic and the measurement are in stage 7.
   - **The dolls stop nesting when the world runs out.** Once the cascades below cover the
     whole world there is nothing outside their reach to draw, so the coarser shells emit
     nothing at all. This is why the vista does not request the SVO root.
   - **The sparse rule.** Each candidate unit is offered to an occupancy oracle before it
     is requested. `SimulationEngine` builds one over `CsgTree::worldBounds()` — a new
     accessor returning the hull of every node's influence. A heightfield exemption was
     added here and then removed again in *the heightmap purge* below; the reasoning that
     produced it was wrong, and the correction is recorded there.
   - **Two sources, one deduplicated set.** `buildNeeded()` merges feedback and vista
     through one `want()` filter, so a chunk both of them name enters the addition queue
     once. Without that the zip would hand one key two slots.

3f. **The heightmap purge.** *Landed.* `TerrainCanvas` no longer comes up:
   `SvoManager::initGlobalCanvas()` refuses and logs why, `EditorVoxelWorld::ensureGlobalCanvas()`
   returns false, and everything reached through them — sculpting, the terrain layer stack,
   the 2.5D fallback — is off with them. The canvas-seeding launches in
   `RockModifierSystem::regenerateChunk()` and `restoreBaseField()` are deleted, so a chunk
   with nothing in it starts as air rather than as ground. The **Terrain Canvas** menu item
   is disabled and the asset browser refuses `.r32` heightmaps.

   **The sparse rule is now absolute.** With no heightfield, the AST is the whole of the
   world, so `CsgTree::worldBounds()` is exact rather than conservative: a unit outside it
   holds air and is never requested. The exemption stage 3e added is gone.

   **A correction, because the record was wrong.** Stage 3e claimed that culling against
   the AST "carved holes out of the terrain — 33,163 units wrongly culled". That reasoning
   was mistaken. The canvas was **inert in both fixtures**: no heightmap layers were ever
   assigned to it, so it contributed no drawn geometry at all. What the exemption actually
   did was suppress correct culling of genuinely empty space. Measured across all three
   configurations — AST-only oracle, canvas-exempt oracle, and purged — the drawn geometry
   is **identical**: `Untitled.scene` L3:8 commands / 61,140 vertices, `Big.scene` L2:28 +
   L3:24 commands / 193,236 + 180,342 vertices. The purge costs nothing visible on either.

   What it buys is the vista's request count: **534 chunks → 3** on `Untitled.scene` and
   **534 → 14** on `Big.scene`, with 33,163 and 20,838 units culled as empty. Baking over
   the 900-frame route falls with it — `[L0:3620 L1:1820 L2:1005 L3:277 L4:98 L5:9]` becomes
   `[L0:300 L1:232 L2:331 L3:12 L4:4 L5:1]` — for the same picture. Nearly all of the
   vista's old volume was air.

   **What this forecloses.** There is no heightfield terrain, so a world is whatever its CSG
   tree and durable layers say it is. Reinstating one means either accepting a conservative
   oracle over the whole world, or building the coarse CPU mirror of the heightmap that
   would make an exact one possible.

4. **Phase 4.** *Landed.* Compaction runs **every frame**, with no dead-fraction threshold
   and no deferred swap. `shouldCompact()`, `compactAtDeadFraction`, `minFramesBetweenSwaps`,
   `m_framesSinceSwap` and `swapsDeferred` are deleted.
   - **The scan produces the offsets that move the vertices.** Per frame the surviving
     blocks are uploaded as `(srcFirst, count, handle)` triples, `algo::exclusiveScan` over
     the counts gives each survivor its new `firstVertex`, `compact_mesh_blocks_kernel`
     copies one block per CUDA block, and `write_mesh_slices_kernel` rebuilds the
     indirection table from the same prefix sums. The host mirror advances by the same
     running sum — the same function of the same counts — because `sliceOf()` and
     `resolveRun()` are read on the host while the draw list is built, and reading the
     table back off the device would be a stall in the middle of Phase 4.
   - **A frame with nothing alive still swaps**, so the caller never has to ask which
     buffer it is looking at. Those frames are counted separately as `compactionSkips`.
   - **Killed entries are still flushed from the host mirror.** The kernel rebuilds the
     live entries; a handle invalidated this frame is not in the scan at all, so
     `publishTable()` still runs at the end of the compaction. The two never name the same
     handle.

   **Measured, 900 frames headless.** Dead weight collapses: `Untitled.scene` **18% → 1%**,
   `Big.scene` 0% → 0%. Compactions go **5 → 296** and **3 → 585**. Both scenes stay at the
   50 fps cap.

   **The cost is not "a fraction of a millisecond", and the roadmap was wrong to predict
   that.** Per compaction: `Untitled.scene` mean **401 µs** (peak 828 µs) over 190 blocks;
   `Big.scene` mean **2,321 µs** (peak 3,713 µs) over 683 blocks. Big's live set is 4.9M
   vertices at 60 B, so a compaction reads and writes ~586 MB — at 2.3 ms that is ~255 GB/s,
   i.e. the kernel is bandwidth-bound and close to the hardware, and the expense is the
   volume rather than the implementation. Aggregate GPU time over the route rises from
   roughly 2 ms to **118 ms** (`Untitled.scene`) and **1,358 ms** (`Big.scene`).

   **The trade that buys.** A conditional compaction is a scheduling variable that has to be
   reasoned about on every frame it does not run, and it let the buffer carry 18% dead. The
   price is that the cost is now proportional to **what survives**, not to what died — 2.3 ms
   of a 20 ms budget on the larger fixture, and it grows with the live set. If that becomes
   the binding constraint the answer is to stop relocating blocks that did not move: the
   run-coalescing the old path did is still available on top of the scan.
5. **The great deletion, and verify.** *Landed.*
   - **The spike pass is gone.** `ViewportRenderMode::SpikeHoles` and `Silhouette`, the
     `SvoScoutSpikeTiles` buffer shared with D3D12, `isScoutFeedbackMode`, `kSpikeOutcome`,
     `DebugViewData::spikeBufferIdx`/`spikeTiles`, the `MODE_SPIKE`/`MODE_SILHOUETTE`
     branches and the `kSpikeColour` palette in `debug_view.hlsl`, the viewport legend, the
     `spike_tiles.csv` dump and five shader-parity tests. The render pipeline is the main
     geometry pass and the PageID feedback target, and nothing else. `SvoScout`'s march
     survived this stage because its remaining consumer was the streamer's own prefetch
     queue. **That reprieve is over — see stage 6.**
   - **PageID feedback has a switch.** `VirtualGeometryManager::setFeedbackEnabled()`, a
     checkbox in the editor's *PageID feedback* panel, and a per-frame `N from feedback,
     M from the vista` readout beside it. With it off, Phase 1 ignores the visible set
     entirely and the vista is the sole driver — which is what makes the shells' rotation
     invariance and their empty-space culling something you can watch rather than assert.
     The buffer is still filled and still drawn; what stops is the cache listening.
   - **Orphans deleted:** the near-field scheduling tier's last remains
     (`nearFieldRadius`, `nearFieldChunks`, `setNearFieldRadius`) — the queue's own
     nearest-first order replaced it in stage 2; `deferredBlocks`, hard-zero since the job
     queue died; and `SvoManager::bakeHeightmap()`, which needed the canvas.
   - **The last heightmap door is shut.** `Voxelizer::voxelizeHeightmap()` — the `.r32`
     import — refuses and says why. `TerrainSource` and `rebuildChunksFromHeightmap` stay
     as reachable-but-unfed code rather than being torn out of the asset pipeline; nothing
     can set a terrain source any more.

6. **The render list, and the death of the raymarcher.** *Landed.*

   - **`SvoScout` is deleted, and with it the last directional query.** `svoScout.{h,cpp}`,
     `src/kernels/svo_scout.cu`, `test_svo_scout.cpp`, the `SvoScout` ctest entry, the
     `ScoutView` the editor assembled from the camera basis every frame, and the streamer's
     `scoutEnabled` / `scoutBudgetDivisor` / `bringUpScout()` / `takeCoarseScoutRequests()`
     surface. **The streamer now uses the vista's paradigm at chunk granularity**: a radial
     `m_loadQueue`, filtered to what the AST and the durable layers say is non-empty, taking
     `1/prefetchBudgetDivisor` of the tick's chunk budget with whatever it leaves falling
     through to the PageID-driven visible queue. The rule for the streamer is now the vista's
     rule -- *a sphere around the camera, never a cone in front of it* -- so a camera that
     spins finds its chunks already queued and turning costs nothing.

     `test_svo_layer_topology.cpp` kept its coverage without the march: the cold-load fixed
     point and the closure under parenthood are read out of the **tables** now, which is
     where they had to hold all along. The scout could rebuild its own closure per march;
     the draw side reads the tables every frame.

   - **Conservative non-empty flags: what was actually wrong.** The coarse tables were
     already conservative and remain so *by construction* rather than by maintenance -- they
     are born `SVO_PAGE_COMPRESSED` and **no path writes `EMPTY` into them**
     (`stampCoarseTopology` and `revokePageEntry` both refuse a non-pending state), so no
     parent can be less conservative than its children.
     `SvoManager::auditTopologyConservatism()` walks LOD0 against every ready cascade and
     holds that down; `ACoarseEntryCanNeverBeToldItIsEmpty` is the construction it rests on.
     There is deliberately **no ancestor-stamping pass**: it would be a no-op today and dead
     code tomorrow.

     The two things that genuinely manufactured a false "empty" were elsewhere:

     1. **`VistaManager` built its unit boxes from `getVoxelSizeY/Z`.** Those describe the
        authored box, not the grid -- the kernels place every chunk with the X-derived voxel
        size on all three axes. On `Untitled.scene` (128x20x128 over 2000x300x2000) that is
        15.0 m against the kernel's 15.625 m, so the box handed to the AST occupancy oracle
        named a volume nothing occupies and **culled units that hold geometry**. Unlike the
        streaming heuristics this is placement, so the cost was a hole rather than a ranking.
        Now one `m_chunkSpan` from `voxelizePageSpan(world, 0)`, with
        `TheUnitBoxIsTheOneTheKernelsFill` pinning it against an *anisotropic* fixture --
        a cubic test world makes X, Y and Z equal and hides the entire class.
     2. **A mesh allocation failure was recorded as emptiness.** `publishBatch()` inserted
        into `m_emptyPairs` whenever the published run was invalid, which is true both for
        "the estimate measured zero vertices" and for "the mesh pool refused the block". The
        second is not permanent and must stay askable; it now keys on `chunk.vertices == 0`.

   - **`VistaRenderManager` -- what is drawn, decided top-down.** A new device-free entity
     (`vistaRenderManager.{h,cpp}`, `test_vista_render_manager.cpp`) that owns the **pre-cache
     vista list**: `VistaManager::needed()` verbatim, before the geometry cache has been asked
     anything about it. That list is the traversal's domain. From each vista unit it drills
     down the cascade chain toward the representation the distance bands ask for, and emits
     draw items -- so what is drawn is a function of the shells rather than of whatever the
     cache happens to hold. The walk is depth-bounded (`maxDescentDepth`, default 4); without
     that, one LOD4 root standing over a LOD0 request is 8^4 visits.

     Three answers, not two, and keeping them apart is the whole design:
     **occupied** (the AST says nothing can be here -- covered, costs nothing),
     **meshed empty** (the mesher ran and produced nothing -- covered, drawn by drawing
     nothing), and **missing** (nobody has an answer -- a hole). Conflating the middle one
     with the third made Mode A plug empty sky on every frame forever: the plug meshes to
     nothing, the unit is still absent, and the traversal asks again. `m_emptyPairs` is the
     oracle for it, which is the same set the two pulls already filter against.

   - **Two modes.**
     - **Mode A, `MaxDetailWithFallback`.** Split wherever the screen wants finer geometry.
       A sub-node the cache does not hold is **not** covered by drawing its parent -- that
       overlaps the siblings that did arrive -- it is commanded as a `VistaPlugRequest`
       meshed at the missing unit's own extent from the nearest coarse cascade that has a
       run, and it is honestly a hole until the plug lands. This is the same decision
       `test_mesher_plug.cpp` already records: the fallback belongs in the mesher, because a
       draw-side one cannot keep its vertices inside the missing chunk's AABB. The plugs
       re-enter Phase 1 through the same `want()` filter as the other two ways in, counted
       as `plugChunks`.
     - **Mode B, `SeamlessResidency`.** Split only where the whole subtree can be covered
       from what is resident now; otherwise draw the group. No overlap, no hole, and the
       detail arrives a frame or two later. `heldCoarse` is what that costs.

   **Measured, 900 frames headless, `--render-list --no-feedback` (the vista is then the only
   thing filling the cache AND the only thing drawing from it).** At the final waypoint, the
   record walk and the render list disagree at the same instant:

   | | `Untitled.scene` | `Big.scene` |
   |---|---|---|
   | record walk (`Draw resolution`) | 8 exact, **4 HOLES** | 51 exact, **11 HOLES** |
   | render list, seamless | 5 drawn, **0 holes**, 1 held coarse | 40 drawn, **0 holes**, 4 held coarse |
   | render list, max detail | 6 drawn, **0 holes**, 0 plugs | -- |

   The two counts are over different domains -- the record walk counts per-record holes over
   everything resident, the render list counts per-unit holes over the vista's own units -- so
   this is not "the same number improved". It is the stronger claim that **over the volume the
   vista covers, the traversal leaves nothing uncovered**, which the record walk cannot even
   state because it cannot see a unit that is absent from the cache.

   **It is OFF by default, and this is the reason.** The render list's domain is the vista.
   With PageID feedback ON the cache also holds chunks no shell named, and those would stop
   being drawn -- a visible regression. Making the entity complete under feedback means merging
   the feedback units into the root set as a *partition*, which is the roadmap item below.

   **Deferred, deliberately: PageID visibility culling of excess vista nodes.** Vista geometry
   guarantees a hole-free horizon; PageID feedback says which part of that horizon is actually
   on screen. Culling the rest out of the cache is **not** implemented and must not be yet:
   every vista node stays cached whether or not it is in the frustum, because that is exactly
   what makes a 180-degree turn free. Doing it properly needs (1) the feedback set merged into
   the render list's roots as a partition rather than a second overlapping domain, (2) a
   hysteresis that survives the feedback buffer's own noise -- one heartbeat is an
   8x8-downsampled, Halton-jittered, few-frames-stale sample, and measured 0/1/10/21/29/62/82
   unique requests on the *same static scene* -- and (3) a rule for what happens to a culled
   node's ancestors. Until all three exist, culling against feedback trades a guaranteed
   horizon for a sampling artefact.

7. **The cubic clipmap, and a seam that is provably closed.** *Landed.*

   **The spherical shells were unfixable, and here is the arithmetic.** A cascade covered a
   ball of radius R=4 in its OWN units and cut a hole of `ceil(R/2) = 2` units for the
   cascade below, which covered a ball of radius 4 in units half the size. Those two sets
   are digitisations of the same physical radius on two different lattices, and a
   digitised ball is not closed under refinement: the cascade-i unit at offset (2,0,0) is
   inside the hole (r² = 4 ≤ 4), and its child at cascade i-1 offset (5,1,1) is outside the
   fine ball (r² = 27 > 16). Nobody draws it. Enumerated over one boundary: **58 chunk
   cells claimed by nobody, and 206 claimed by both.** No amount of tuning R or the hole
   formula removes this — it is a property of digitising a curve, and the fix has to change
   the shape.

   - **Nested clipping cubes.** Cascade *i* covers a half-open axis-aligned box in CHUNK
     space, `[lo, hi)`, of half-extent 4 units per axis. Its cutout is **the box of the next
     live cascade below it — the same six integers**, not a rounded copy. Telescoping over
     the live cascades, the union of `box_i \ box_{i-1}` is exactly `box_top`, with nothing
     counted twice. That is the whole proof, and it is an identity rather than two
     calculations that have to agree.

   - **The alignment is what makes the identity legal.** A box's boundaries are snapped to
     the unit size of **the next LIVE cascade above it**, not of its immediate neighbour.
     So a box is always a whole number of the units of the cascade that has to cut a hole
     for it, and the cutout can never land half-way across a coarse unit. Reaching for the
     immediate neighbour instead is a real bug and the tests catch it: sabotaging
     `alignmentFor()` to `coarseGroupSpan(lod)` produces **10,016 overlapping chunks** in
     the sweep.

   - **Half-extent has a floor of 2, and it is load-bearing.** Containment needs
     `half(i) >= align(i)`; at half-extent 1 the coarse box stops fitting round the fine box
     it cuts a hole for. `initialize()` and `setConfig()` raise anything lower rather than
     honouring it, and a test pins that.

   - **Rebuild is still boundary-triggered, and now on a COARSER boundary.** A box moves
     only when the camera crosses one of its alignment boundaries — the next live cascade's
     unit — so deep cascades are rebuilt even less often than under the spheres. Measured:
     **74 rebuilds against 767 ticks held still** on the 900-frame route, in line with the
     spherical figure.

   **The seamlessness proof** (`test_vista_manager.cpp`). Occupancy culling is deliberately
   *off* for it, because a sparse oracle would make every gap look intentional. Each
   requested unit is expanded into the chunks it covers, clipped to the world, and every
   chunk is counted:
   - **zero overlaps** — no chunk claimed by two cascades;
   - **zero gaps** — every chunk of the outermost box is claimed by exactly one;
   - **zero strays** — nothing requested from outside the outermost box.

   Run at the world centre, across a **24-position sweep** (unit boundaries, one chunk
   either side, and fractional offsets inside a chunk — integer truncation is
   position-dependent and hides at the centre of a cubic world), with a **dead cascade in
   the middle** of the live mask, and with **LOD0 masked off** so a coarser cascade is the
   finest live one.

   **Guaranteed vista residency.**
   - *Priority.* `NeededChunk`/`AdditionCandidate` carry `guaranteed`, set by the vista and
     not by feedback or by plugs. `sortAdditionQueue` orders **cascade first, always**, then
     guaranteed, then distance. The priority may never reorder across cascades: the
     coarse-to-fine order is what keeps an ancestor ahead of its children, and that
     invariant outranks any guarantee. A guarantee also propagates **up** through
     `expandNeededAncestors`, because the ancestor is what the puller reads while the chunk
     itself is still baking.
   - *Eviction immunity, with no pin.* This was already true and is now asserted: the
     eviction queue is **built without** the needed set rather than filtered afterwards, so
     a vista chunk inside its box is unnameable rather than merely unlikely. No refcount is
     held across time — see the pull-only frame's rule about protection being a
     queue-construction filter.

   **Measured, 900 frames headless, `--render-list --no-feedback`.** The render list reports
   **0 holes at every heartbeat after the cold start**, on both fixtures and in both modes:

   | | first heartbeat (frame ~120) | steady state |
   |---|---|---|
   | `Untitled.scene`, seamless | 0 holes | **0 holes**, 8 drawn |
   | `Big.scene`, seamless | 600 holes / 1064 roots | **0 holes**, 42 drawn |
   | `Big.scene`, max detail | 2457 plugs, 2457 holes | **0 holes**, 42 drawn |

   **The one non-zero reading is a residency transient, not a seam**, and saying otherwise
   would be wrong: at frame 120 on `Big.scene` only 227 of 1064 roots had been baked. It is
   zero from the second heartbeat on and stays there. A topology gap is what the unit test
   proves cannot exist; a chunk that has not finished baking is a different claim.

   **The cubes cost more than the spheres, and that is the real trade.** On `Big.scene` the
   density arena goes **3,207 → 5,610 of 8,192 slots** and the geometry cache **543 → 964
   chunks**; `allocFail` stays 0 on both. A shell of 2R units cubed minus R units cubed is
   ~7R³ units per cascade against the ball's ~4πR³/3 minus its hole, so roughly 3x the
   requests before the AST culls them. At 68% of the arena there is headroom but not much:
   **a larger world or a bigger half-extent is where this starts refusing**, and the knob to
   reach for is `halfExtentUnits` (floor 2), not the shape.

**A legacy test may go red here, under one condition.** A test that asserts a deprecated
mechanism — `pinCount`, LRU victim order, multi-frame bake states, the write-back encode gap —
is rewritten or deleted in the same change that retires what it covers, and the retirement is stated in that
commit. A test covering math, codecs, bitstreams or foundational engine behaviour going red is a
defect in the new code, never a stale expectation, and is never resolved by editing the test.

---

## Active — the two injectors

The ABM and `OfflineVoxelizer` are one mechanism at two time scales, and they are being built
together so they cannot drift into two designs. Both obey rules 1, 2 and 8 without exemption:
read from wherever the density lives, mutate **private scratch**, write **durable**, and let the
cache come and collect. Whatever the ABM settles about scratch ownership, deferred persistence and
the injection phase is what the voxelizer follows.

### The Autonomous Brush Manager

**Resumed.** It is the smaller of the pair and the reference implementation of the shared shape.

`autonomousBrushManager.h` carries the four-source fetch, the stroke lifecycle and the
`PingPongMeshCache` hand-off. There is no `.cpp` yet and the header is listed in
`cmake/ProjectSources.cmake` as a header only.

Order of work: read path → mutate and inject → deferred persistence → purge
`ResidencyMode::Forced`.

**There are five sources, not four, and `Empty` is not one of them.** Resident page, durable
store, L2 sector store, layer file, CSG regenerator — and a `get()` miss on all five is *only*
lawful for a chunk the CSG stack genuinely does not describe. Treating a miss as empty writes air
where the terrain was; `BrushSource::Empty` records that outcome, it does not authorise it.

**`ResidencyMode::Forced` is what this replaces.** It survives in one caller —
`RockModifierSystem::materialise()`, which faults, pins and mutates in place. That is the inverse
of rule 1 and it dies when the ABM's write path can carry the same edits.

**The stroke lands at every cascade that is resident, not at LOD0.** A LOD0-only brush leaves the
distant view showing pre-stroke terrain until the coarse pages happen to be refetched, which is a
visible artefact and not an acceptable lag. `injectCoarseCascades` is the shipping configuration.

The two hazards that made this look unsafe are real, and each has a resolution that is now part of
the design rather than an open question:

- **Inject by exact key, never through a fallback pointer.** The danger was that a LOD0 lookup
  returns a coarser page shared with 63 other chunks at LOD2, or 262,143 at LOD6, so writing
  through that pointer smears one chunk's edit across every sharer. The fix is not to refuse the
  write — it is to stop treating the returned page as a stand-in for the level that was asked for.
  For each cascade *l* the ABM computes the stroke's own ancestor key at *l* and looks *that* key
  up. A hit is injected into; a miss is skipped, and the durable write is what makes it correct
  later. A page reached by its own key is never someone else's page, so sharing stops being a
  hazard: the ancestor's correctly-filtered value is the right value for every chunk under it.
- **Bank before you inject.** A coarse page is a lookup, not a downsample, so an injected value
  that the cascade's own refill will not reproduce reverts silently on the next `fillGroup()`. The
  ordering is therefore fixed: the coarse result is written to that cascade's sector store
  *first*, and the injection into the resident page is a latency optimisation over a fetch that
  would now return the same bytes. Durability precedes visibility at every level, not just LOD0.

**Coarse injection is a filtered downsample of the mutated scratch, per rule 6.** Point-sampling
the fine result into a coarse page aliases, and at speed the aliasing crawls. `injectDownsampleChain()`
low-passes the stroke's scratch over each coarse voxel's box; it does not decimate.

**What is genuinely still open** is the ordering guarantee, not the correctness one: the ABM holds
no pins, so what protects a page between the lookup and the write is a frame ordering rather than a
lock. That is the "temporal barriers" item under Future steps, and it is the reason the injection
point has to be a single named phase of the tick.

### Isolated voxelization

**What already holds.** `OfflineVoxelizer` owns a private 2 MiB scratch allocation, its own
stream, its own `CsgEvaluator` and its own `SectorEncoder`; `VoxelizeTask` runs it on a worker
thread that binds the CUDA context itself, with an atomic cancel and an atomic page counter. The
density arena and the SVO page tables are not reachable from the pass. That half of rule 1 is
already true and is not being rebuilt.

**What now also holds.** The four items below were open and are closed; `finishVoxelize()` no
longer exists.

- **The bake streams; it is not a whole-layer transaction.** `OfflineVoxelizeRequest::sink` takes
  each sector as it is encoded, and `sectorStoreSink()` binds that to the layer's own
  `SectorBitstreamStore`. Peak host memory is one sector, not one layer.
- **Publication is separated from mutation, and is sliced.** `settleVoxelize()` registers the
  layer and opens a stamp cursor; `drainVoxelizeStamp()` walks it at `kStampSectorsPerFrame`
  sectors per tick, so no frame carries the whole walk. `markDensityDirty()` is called once, at
  the end, as its own act.
- **Progress is per cascade, in one unit.** The bake reports through `core::AsyncProgress` as
  `beginPhase(cascade, cascades + reserved)` with the fraction inside a phase being that
  cascade's own sectors done over sectors to do. The publish is the reserved final phase.
- **The editor reads it.** `EditorApp::drawBakeOverlay()` draws the bake's `AsyncProgress` as a
  bottom-right overlay with the layer uuid, the phase label and a cancel button, while the editor
  stays live.

**What does not hold yet:**

- **One pass at a time is a resource constraint, not a policy.** `CsgEvaluator` is single-stream
  and the voxelizer owns one encoder, so a second concurrent pass needs its own evaluator, encoder,
  scratch and stream. Until it has them, refusing the second pass is correct and must stay stated
  as the reason.

#### A coarse group is not its corner chunk

**Strict octree inclusion: a cell at cascade N holds matter if ANY of the cells under it
does.** The bake already obeys this on the write side, and not by downsampling -- there is no
mip filter and no arithmetic average anywhere in `OfflineVoxelizer`. Each cascade is evaluated
independently from the CSG at that cascade's own `voxelStep`, and the two conservative steps
are `computeVoxelizeFootprint()`, which maps *both* corners of the fine box through
`coarseGroupOf()`, and `csgCoarseQueryBounds()`, which probes the full coarse page span plus a
voxel of margin. A coarse page's probe box therefore contains the union of its eight children's
boxes by construction.

**The violation was on the read side.** `CoarsePager::blendLayersInto()` decided whether a
baked layer contributed to a coarse group with
`layer->covers(anchor.cx, anchor.cy, anchor.cz)` -- and `anchor` is `gx * span`, the group's
*corner* chunk in fine coordinates, while `covers()` tests the layer's fine footprint. That
judges a parent by one of its eight children.

The failure scales with the cascade, which is why it read as "holes when you zoom out". A group
at cascade N spans `2^N` fine chunks, so once `span` exceeds the footprint's offset from the
grid origin, *every* group's anchor falls outside the footprint and the layer contributes
nothing at all. On `Untitled.scene` (footprint `[57,0,57]..[71,11,71]`) that is every group at
L7 and above.

Measured A/B at `(0, 3000, -6000)`, the same bake, the predicate the only difference:

| cascade | `covers(anchor)` | `coversGroup(anchor, span)` |
| --- | --- | --- |
| L6 blends | 1 | **3** |
| L7 blends | 0 | **1** |

`refills` was identical (7 and 2) across the A/B: the same groups were asked for, and the
difference is purely how many of them the layer was permitted to answer. The fix is
`VoxelLayerDesc::overlapsChunkRange()` behind `VoxelLayer::coversGroup()`, which is the range
overlap the rule actually calls for.

⚠️ **This does not surface as a `HOLE` in the render list.** Both sides of the A/B report
`0 HOLE(s)`. A dropped layer contribution is a coarse page that draws and is *missing matter*,
not a unit nobody has an answer for -- so the far field thins out silently. The counter that
shows it is `Coarse Ln: ... blends`.

**Still open, and a different question:** the bake point-samples the SDF at each cascade's own
step, so a feature thinner than a coarse voxel can vanish from a coarse cascade. That is
inherent to evaluating rather than downsampling, and the conservative answer for it would be to
dilate the band with the cascade, not to change the aggregation rule. Nothing measured so far
needs it.

#### A baked layer is world, and the AST is only half the answer

**Voxelizing a layer destroys the primitives it baked.** That is the point of the pass -- the
frozen layer replaces them -- but it means the CSG tree is not a description of the world once a
bake has published. A scene whose every shape has been baked has an *empty* AST and a full world.

This was measured on `Untitled.scene`: the empty-space culling oracle bound in
`SimulationEngine` asked `csgTree().worldBounds()` and nothing else, so at the instant the bake
published, the render list went from `508 root(s) ... -> 341 drawn` to `508 root(s) ... -> 0
drawn | 508 culled empty`. The geometry did not fail to stream; it was culled as sky. Everything
downstream was working -- the bake wrote 2931 pages across 11 cascades, topology stamped, and the
compositor blended the layer -- and none of it could be seen.

The rule is now one named function, `worldMayHoldGeometry(astReach, bakedReach, box)`, over the
world's **two** density sources: the live CSG tree, and the layers already baked out of it. A
layer's reach is `layerFootprintBounds()`, which is `pageBoxWorldBounds()` at cascade 0 over its
chunk footprint -- the same arithmetic the bake and the estimate use, so the three cannot drift.
`LayerOccupancyTest` pins it device-free.

**A still camera does not rediscover this on its own.** The vista caches its shells until
something invalidates them, so publishing a layer calls `noteVoxelLayersChanged()`, which is
also what the cold `.voxel` sidecar load calls. Without it the answer changes and the shells do
not.

#### The compression path is proved against the raw path, at every cascade

**The codec is lossless or it is broken.** It reconstructs the bytes it was handed; there is no
tolerance, no epsilon and no "close enough at distance". `VoxelStorageMode::Raw` is the reference
implementation of the same pass, so the two modes give the engine an oracle it does not otherwise
have — and the isolation this work is being done for is what makes the comparison meaningful:
a pass on private scratch is reproducible, so two bakes of one scene must agree exactly.

The obligation, stated so it is checkable:

- **Bake twice, compare decoded bytes.** One pass with `Compressed`, one with `Raw`, over the same
  tree and bounds. Decode both back to dense pages and compare **byte for byte**. Comparing
  container sizes, page counts or occupancy masks is a structural check and does not discharge this.
- **At every cascade, not at LOD0.** A layer stores all LODs down to max depth per rule 4, and the
  codec is LOD-blind — it takes no cascade — so a defect that only shows at LOD3 is invisible to a
  LOD0 comparison. The sweep runs over every cascade the footprint reaches, and a cascade the
  footprint reaches but the pass did not store is itself a failure.
- **The destination is poisoned before each decode.** A decoder that writes only the voxels it
  reconstructs and a decoder that overwrites the whole page are indistinguishable on a
  freshly-zeroed destination, and the engine's pages are recycled rather than fresh. The test must
  be able to tell "wrote air" from "did not write".
- **The comparison runs off the main thread**, through the same `VoxelizeTask` the editor uses. A
  correctness oracle that only holds on the synchronous path does not cover the path that ships.

**This test is written before the code that fixes what it finds, and it is expected to fail when
first written.** A red test here is the specification of the defect; whatever it reports is
recorded in the commit that turns it green, not here.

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

### 2. Migrate the coarse cascades — **landed**

The pyramid and the cascade-major order are load-bearing now. Residency planning is a real
chain operation across eleven levels rather than a single-level grant:
`GlobalPageManager::planResidency()` runs `expandNeededAncestors(m_needed, maxLod())` before it
builds either queue, so asking for a fine page funds every ancestor of it, and a guarantee
propagates *upward* — an ancestor of a guaranteed chunk is what the puller reads while the chunk
itself is still baking.

`CoarsePager` registers every cascade it handles with the shared ledger and allocates nothing of
its own; it is a filler over pages the plan already granted.

**Cost, as designed:** ~14.3% ancestor overhead on the page budget for a dense resident subtree
(the series `1 + 1/8 + 1/64 + ... = 8/7`), plus a permanently resident root set.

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

## Future steps

**Purge the read-only cache's write path.** Promoted out of Future: this is stage 1 of the
four-phase migration above. `DensityArena`'s encode path, `edited`/`voxelized` stickiness and
`collectEncodeCandidates()` are not merely dead weight under rule 2 — they are what the
write-through conversion has to remove before a generation counter can be deleted safely.

**Purge `smoothPool`.** It spans `engineConfig`'s `smoothPoolMB` and `smoothPoolFloorFor()`,
`VramBudgetManager`, `extractSmoothMesh()` and the draw pass's immediate-mode branch. Blocked
on: nothing.

**Break the ghost-neighbour cascade.** The mesher's backward residency neighbours are what
announce those chunks as having new density, which is what queues them to be meshed at all.
Coverage must not depend on a residency side effect. Phase 1 is what breaks it: the boundary
neighbourhood is an explicit member of the needed set, so those chunks are announced deliberately
rather than as a side effect of somebody else's fault-in. Blocked on: Phase 1 landing.

**Temporal barriers.** Answered by Phase 3, and no longer an open design question. What protects
a page mid-injection is the frame ordering, the injection point is a single named phase, and the
double-buffered page tables are what make the ordering free of a stall. The remaining work is
naming the ABM's phase, not designing the barrier.

**Snapshot mechanism for the voxelizer.** The offline pass runs synchronously on private scratch
on a worker thread, and an edit landing mid-pass produces a container from before the stroke that
is written after it. Global invalidation is what closes it: a chunk invalidated while a pass holds
it is dead to the pass too, so the pass drops that chunk's result rather than writing it, and the
generation entity re-evaluates it. This must not be re-solved with a generation counter on the
source density. Blocked on: global invalidation landing.

**Feedback wire format.** `pageIdFeedback.h` packs a 28-bit macro index — a finite-grid index
that cannot address an infinite world. The feedback pass must send chunk coordinates or a hash
key. Blocked on: the hash table's key format, which it should share.

**Legacy test purges.** The four-phase migration retires `workingSetLockTicks`, `lastSeenTick`,
the arena LRU, `pinCount`, the transaction machinery and the threshold-driven swap, so
`test_density_arena.cpp`, `test_cascade_budget_coordinator.cpp`, `test_ping_pong_mesh_cache.cpp`
and `test_mesh_eviction_governor.cpp` all lose cases. Each list is executed in the same change
that retires the mechanism it covers, and every retired suite must have its `add_test()` entry
removed in the same change — a `--gtest_filter` that no longer matches a fixture leaves the suite
dark rather than failing.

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
- **A per-axis world-to-chunk conversion is still live in two places** — `collectPromotionBounds`
  and `distanceSqToChunkCentre`. Each computes a chunk's world position from `getVoxelSizeY/Z`
  and so drifts from the kernels per rule 5. These two are scheduling and streaming heuristics
  rather than placement, so the drift costs ranking accuracy rather than misplaced geometry —
  but they are the same defect and should be converted through `voxelizePageSpan()`.
  `svoScout::dispatch` went with the raymarcher. `VistaManager`'s was **not** a heuristic and is
  fixed in stage 6: it built the box the AST occupancy oracle is asked about, so the drift there
  culled units that hold geometry.
- **`parentKeyOf()` is an arithmetic shift, not a divide.** A divide rounds toward zero, which
  folds geometry across the world axis: chunks -1 and -2 are siblings, -1 and 0 are not.

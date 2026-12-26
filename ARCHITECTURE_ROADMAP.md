# Architecture Roadmap

The clean-architecture migration: the laws the engine is being rebuilt around, what each
step guarantees once it lands, and what the next step is blocked on.

**This is a blueprint, not a changelog.** A step that has landed keeps one or two sentences
saying what it now guarantees. How it got there — the measurements, the bugs, the rejected
alternatives — belongs in the commit that made the change, not here.

---

## The governing rules

**1. Render residency belongs to the camera.**

This rule takes precedence over all historical notes. Only camera visibility (including the
camera's coverage shells), dependencies of that visibility, LOD priority, memory budgets and
temperature from the last camera-visible frame may determine residency. This applies to
density, meshes, unpack caches and streaming queues on both backends. Reserving a page,
reading it, regenerating content, pinning it or finishing an I/O operation never heats it.
A dependency can be protected without being visible. Victims are selected fine-first, then
oldest camera observation first within a cascade. New unseen pages start cold.

**2. Authoring owns independent storage and execution.**

The brush, procedural editor, voxelizer and codecs cannot allocate, reserve, pin, promote,
evict or write render pages. Reading a resident page to seed an edit is also forbidden.
A sector read may bring sibling bytes into staging. It cannot grant sibling render slots,
even with free capacity. Debug probes cannot fault pages. The renderer owns all page table
writes and may discard any mirror without writing back.

An immutable content publication can change the answer to an occupancy query inside the
camera's coverage. It cannot nominate a key for admission. A stale page retains its slot,
age and ordinary eligibility for eviction. Refresh requires a current visibility dependency
and bounded frame work. Never use a dirty list as a visibility list.

A private GPU transaction publishes the fine page and its filtered ancestor chain to
one versioned provider. On pressure, defer admission or retain the pending result.
A missing record permits regeneration. A pending or failed read never does.
Disk snapshots bind the grid, edit revision and immutable layer files in one manifest.
Only the owning scene thread may activate a validated replacement.

An incomplete source may defer publication. Keep the last complete visible data or
a ready covering parent. Revalidate asynchronous work against current visibility,
the exact cascade and its sample dependencies before publishing or evicting.
A busy staging slot is backpressure. Queue completion confers no residency rights.

See the [ownership diagrams and audit](docs/wave3.md) and
[Wave 3.1 release assessment](docs/wave3.1.md).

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

Visibility and ranking are read-only. Matching fixes the batch and budgets before
submission. Phase 3 owns the residency changes and table flip. Phase 4 consumes the
published tables and produces geometry. Fences protect actual GPU dependencies.
No authoring work can grant a lease on a renderer allocation.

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

Host staging leases can protect bytes used by an I/O worker. They never protect a render page.

### Publication and refresh

A committed raw edit is an exact page override in `VoxelDataProvider`. A single transaction
publishes a child and its filtered cascade chain in RAM. The disk worker owns immutable
references until the journal write succeeds. Save and close drain pending writes. A failed
write retains the only valid density and applies backpressure. Uncommitted GPU work is
private. Only an absent key permits procedural regeneration. A pending read preserves the
previous result or defers publication. Revisions protect content integrity and never enter
the temperature or victim order.

The renderer composes the procedural scene and stored layers where there is no override.
Coarse keys use that cascade's integer coordinates. The brush replaces the affected
octant with box-filtered values and preserves other octants. A mesh depends on the exact
samples it reads, including boundary faces, edges and corners. A visible stale run can spend
mesh work in its existing slot. An unfunded replacement keeps the last published run.
A full scene or grid replacement has a new identity and may reset the ledger.

## The async contract

**The offline worker reports through a progress cell and a result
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
  validating layer metadata) runs on the worker or is spread across frames, because "the worker was async" buys nothing if the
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

- The **addition queue** holds only real addition candidates: **`CameraNeeded && NOT Resident`**. A refresh carried in the same vector is a separate work kind and never consumes a victim.
- The **eviction queue** holds only real eviction candidates: **`Resident && NOT Needed`** — and,
  by the filter below, not a parent with resident children.
- A chunk that is **Resident and still Needed** enters **neither** queue. It is not added, it is
  not evicted. A refresh may name its existing slot without consuming supply.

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

## Coarse density filtering

Both GPU evaluators use four quadrature samples in world space at coarse steps.
This filter approximates coverage and can miss thin features. An analytic integral
for a composed CSG expression remains a research option. Stored layers keep their
own filtered cascades. The edit provider stores filtered ancestors in the same
transaction as the fine edit. All three sources use the same X-derived voxel pitch.

## CUDA rendering components

| Component | Guarantee |
|---|---|
| `UnifiedPagePool` | One contiguous region of uniform 32 KiB pages behind every cascade. Zero external fragmentation by construction. |
| `CascadeBudgetCoordinator` | Sole owner of the `PageKey -> page` ledger, and passive: it applies the operations it is handed and searches for nothing. Refuses an orphan. **Wired for all eleven cascades** — built with `maxLod = SVO_MAX_LODS`, `DensityPager` registers cascade 0 and `CoarsePager` registers the rest. |
| Density victim selection | `GlobalPageManager::planResidency()` is the only place a density victim is chosen, over the geometry frame's own sorted queues in `virtualGeometryFrame.{h,cpp}`. There are **no per-cascade ceilings**: `zipDensity` takes a victim when the pool has no free page and for no other reason, exactly as the geometry zip does. |
| Double-buffered page tables | The fine table and the ten coarse tables have two device buffers each. Writes land on the back; Phase 3 flips. 1.43 MiB more VRAM on the editor world. |
| `PingPongMeshCache` | The CUDA geometry store. Two linear buffers plus a frame scratch, compaction instead of a free list, handles stable across compaction, zero CUDA allocations at runtime. |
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

## Four-phase implementation

1. `VistaManager`, PageID feedback and coverage plugs provide the needed set. Only that set
   can ask for geometry. Occupancy includes procedural sources, stored layers and exact
   overrides. A still camera rechecks its coverage after publication.
2. `VirtualGeometryFrame` ranks and matches additions against free slots and eligible leaves.
   `GlobalPageManager` plans the matched batch's density and boundary dependencies. Existing
   stale runs can be replaced without taking another mesh slot. DX12 reserves separate
   refresh capacity so a dirty run cannot displace an admission.
3. The manager applies the plan and flips the table set. CUDA page faults read exact
   overrides before streamed sectors and procedural composition. The paged streamer
   accepts camera feedback only. A camera window may stage sector bytes independently
   of granting a physical page.
4. Mesh the funded batch, compact surviving vertices and publish the packet behind the
   compute fence. A pending or superseded dependency withholds its replacement.
   `MeshResolution` tracks camera observation separately from mesh production.

**Virtual terrain and hybrid sculpting** (under validation). Retired canvas entry points stay
disabled. A scene provider publishes local height spans and masked voxel bricks through
a durable journal. Only Vista, feedback and their coverage dependencies admit mirrors.
See the [storage contracts](docs/wave4-contract.md), [Wave 5 ownership diagram](docs/wave5-architecture.md)
and [release gates](docs/wave5.md).

**Wave 5.1 local evaluation** ([audit](docs/wave51-inheritance.md), [replay guide](docs/wave51.md)).
Both backends now prioritize the selected brush cover and rotate outstanding levels.
CUDA can finish a victim-free camera estimate during a continuous stroke. Sparse
edge families survive a 30-tick observation gap within the existing page budget.
Next, qualify moving-camera admission and edit latency under contention, close legacy
camera and Mountain image discrepancies, and exercise signed installation and upgrade.
Keep the production gate closed until these have independent evidence.

**Shared camera policy and continuous authoring** (partially integrated, release blocked).

- Vista bootstraps the active volume. Uniqued PageIDs refine it at their recorded epoch.
  Use cascade coordinates at the policy boundary. Heat the selected coverage run in its
  own cascade. Track positive owners, gradients and ancestors explicitly.
- Both paths use the shared adaptive controller and geometry queues. Charge both mesh
  buffers to the scene limit. Admit up to 24 logical meshes and eight retained replacements
  per step. Physical halos and scratch must be counted separately. Require matched
  pressure decisions in `Wave5Parity.MatchedDensityDecisions1537` and both original
  isolation fixtures. Check disposal through the owning pager and stable bindings.
- Render admissions come exclusively from camera demand. Authoring samples privately,
  publishes regional revisions and can refresh existing mirrors in place. Continuous input
  owes one publication for every valid held frame including zero motion. A discrete stamp
  fires once. Keep the same transaction through commit or withdrawal and preserve history.
  Fail explicitly on GPU or storage exhaustion. Preserve source representations and use
  sparse queries throughout. Keep one Sculpt palette and input owner in EditorApp.
- Enforce payload and journal limits before staging or appending. Prove total storage
  bounds including metadata, readers and recovery files before declaring storage closed.
- Gate removal of alternate execution paths on equivalent tests. Require per-frame key,
  heat, admission, LOD, slot and visibility comparisons plus pixel checks at pressure and
  after cuts. Resolve divergent floor decisions, missed frame deadlines, the Mountain
  seam and held-input latency before release. See `tools/validate_wave5.ps1`.

5. **The cubic clipmap and its exact logical partition.** *Landed.* The partition
   proof covers volume membership. Raster continuity across LODs remains a release gate.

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

## Independent authoring and offline voxelization

The editor opens an isolated session journal for each scene. Saving snapshots its committed
overrides to `<scene>.layers/edits.vxd`. Procedural changes publish source metadata.
CUDA `AutonomousBrushManager` and DX12 `Authoring` own their GPU working sets, scratch,
staging and command streams. They serialize overlapping dabs and check expected revisions
before replacing any edited pages. A stroke can span many transactions. Cancellation never
rolls back a committed transaction.

`OfflineVoxelizer` snapshots the source tree, evaluates into private scratch and streams
sectors into a private indexed sidecar. A cancelled, stale or failed result cannot replace
the layer. The scene owner registers a completed layer and signals changed source bounds.
There is no editor topology stamp, cache injection, forced requeue or synchronous primer.
The camera discovers newly occupied units through the same coverage traversal.

#### A coarse group is not its corner chunk

**Conservative occupancy must include the complete group.** The bake already obeys this on the write side, and not by downsampling -- there is no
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

The CSG evaluator uses four world-space quadrature taps at coarse steps on both backends.
This approximate low-pass can still lose sub-voxel features.

#### A baked layer is world, and the AST is only half the answer

**Voxelizing a layer destroys the primitives it baked.** That is the point of the pass -- the
frozen layer replaces them -- but it means the CSG tree is not a description of the world once a
bake has published. A scene whose every shape has been baked has an *empty* AST and a full world.

This was measured on `Untitled.scene`: the empty-space culling oracle bound in
`SimulationEngine` asked `csgTree().worldBounds()` and nothing else, so at the instant the bake
published, the render list went from `508 root(s) ... -> 341 drawn` to `508 root(s) ... -> 0
drawn | 508 culled empty`. The geometry did not fail to stream; it was culled as sky. Everything
downstream was working -- the bake wrote 2931 pages across 11 cascades, and the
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

### 3. Filter quality

Compare the four-tap approximation against a high-resolution reference on thin features
and split programs. Any improved filter must preserve the same shared samples across faces.

### 4. Procedural bootstrap

Use camera coverage to discover units with no PageID samples yet. A spawn can only publish
a new source. There is no synchronous allocation or eviction exception.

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

**Purge `smoothPool`.** It spans `engineConfig`'s `smoothPoolMB` and `smoothPoolFloorFor()`,
`VramBudgetManager`, `extractSmoothMesh()` and the draw pass's immediate-mode branch. Blocked
on: nothing.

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
- **Resolve the edit layer first.** A cache miss can still refer to a journal record.
  Only confirmed absence permits recomposing a chunk from procedural and stored layers.

- **Two different things are called "downsample".** The legacy per-chunk mip chain (32³→16³→8³,
  inside one macro chunk, refreshed after any density write) and the cascade chain (LOD1..LOD10
  over 2^lod-chunk groups) are different structures. Conflating them produces a chunk that is
  correct up close and wrong at distance.
- **Legacy mip addressing.** The paged renderer grants individual slots from the shared
  pool under the camera plan. Unpaged fixtures can still use the legacy allocator.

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

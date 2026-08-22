# Architecture Roadmap

The clean-architecture migration, tracked here. Replaces `SESSION_HANDOFF.md`, which was
deleted at shift 28 — it had become an append-only archive rather than a plan.

**Scope of this document:** what each step changes, what "done" means for it, and what the
next step is blocked on. Not a changelog. A step that has landed keeps one line saying what
it guarantees; the story of how it got there does not live here.

---

## The governing rules

> **1. The editor is an injector, never an allocator.**

A raw voxel edit may not fault a chunk into the `UnifiedPagePool`, may not evict anything,
and may not change what is resident. It reads density from wherever it lives (L2, disk, or
the CSG stack), mutates a private scratch buffer, and then *injects* the result into
whatever the streaming systems happen to be holding at that moment.
`ResidencyMode::Forced` is the inverse of this rule and is being removed.

**ZERO PINNING — the dependency is inverted.** The ABM never pins a cache page and never
holds a lock. It mutates its own scratch and flags the affected chunks `Edited`; the pagers
then fetch and merge those chunks on their own schedule, when they next touch them. The
edit does not reach into the cache — **the cache comes to collect.**

This is what removes the whole class of edit-path deadlock: there is no lock to contend
for, no pin to expire, and no ordering between the brush and the streaming tick to get
wrong. It also means `residentChildren` is the *only* refcount in the system — and it is
**no longer an eviction-blocking refcount**. The paradox it was approved for (a parent's
centre further from the camera than its own children, so a distance-sorted eviction takes the
parent first) is dissolved by making the cascade the outer sort key rather than by counting:
see **"Eviction order"** below. What survives is an **in-flight transaction boundary guard**.
It is **not** a locking primitive and must never acquire a second meaning.

> ⚠️ **The inversion has a cost that must be designed for, not discovered.** A flagged chunk
> is merged *whenever the pager gets to it*, so between the stroke and the merge the pool
> holds pre-edit density. Two consequences: the edit must be durable in the ABM's own store
> the moment it is flagged (a crash before the merge must not lose it), and the visible
> result may lag the stroke by a frame or more. If a stroke must appear immediately, that is
> a job for the mesh path — invalidate and re-bake from scratch — not for a pin.

> **2. The render cache is STRICTLY READ-ONLY.**

`DensityPager`, `UnifiedPagePool` and everything downstream of them are a **mirror of the
durable store, never a source**. Three consequences, and they are the whole rule:

- **No write-backs.** The cache never flushes modified data anywhere. Eviction is a pure
  drop.
- **Isolated mutations.** Editing (the ABM) and voxelization mutate their own scratch and
  write **directly to the durable store**. The cache finds out by fetching, not by being
  told to keep something.
- **Opportunistic batch loading.** When one I/O faults in a sector, the chunks that were
  *asked for* are taken under an `AllocationTransaction`. The remaining siblings are
  inserted **only while the cache has room to spare**, and dropped otherwise. Nothing is
  ever evicted to make room for a chunk nobody asked for.

**This severs eviction policy from data loss entirely.** An eviction bug is now a cache miss
and a visual pop-in. It cannot destroy user work, because the cache never held the only copy
of anything. Every "THE ONE RULE" guard downstream is now belt-and-braces rather than
load-bearing — and `DensityArena`'s encode path, `edited`/`voxelized` stickiness and
`collectEncodeCandidates()` become dead weight for the render cache. **Removing them is its
own step and is not started.**

> ⚠️ **AND THE PREFETCH IS NOW EFFECTIVELY OFF IN STEADY STATE.** The cache runs
> **2048/2048 slots used** — full is the healthy steady state, and the heartbeat says so in
> as many words. "Insert siblings only if there is room to spare" therefore reads, after the
> first few seconds of play, as *never*: measured `sectorPrefetched == 1` out of a 64-chunk
> container on a full cache. One I/O still costs one decode, but the neighbours it brought
> back for free are discarded and re-faulted one at a time — which is the cost the batch
> decode was built to avoid.
>
> Not a bug and not an argument against the law; the law is what removed the corruption. But
> it was a real regression in I/O amplification and it needed a decision:
> **(a)** accept it; **(b)** keep deliberate headroom by evicting *invisible* chunks
> proactively — which is not "forced eviction to fit siblings" and so does not violate the
> rule as written, but is a policy nobody has approved; or **(c)** let siblings displace only
> pages that are *invisible this frame*, a third request mode between Normal and
> Opportunistic.

> ✅ **(c) IS RESOLVED AND IMPLEMENTED — `ReplaceInvisible` IS THE CANONICAL PRE-FETCH
> POLICY. Siblings displace ONLY cold/invisible slots.**
> `AcquireMode::ReplaceInvisible` (`densityArena.h:481`) and `RequestMode::ReplaceInvisible`
> (`cascadeBudgetCoordinator.h:245`) are the same mode on the two sides of the handoff;
> `CoordinatorResidency` maps one onto the other (`coordinatorResidency.cpp:83`), and
> `DensityPager`'s sibling loop is its only caller (`densityPager.cpp:596`).
>
> **The law it keeps is "unrequested never costs requested."** A chunk visible this frame was
> requested this frame, by definition of how visibility is stamped — so restricting the
> search to invisible pages gives exactly the guarantee `Opportunistic` gives, spent over a
> larger candidate set rather than surrendered. `Opportunistic` takes free pages only and
> leaves `opportunisticReserve` untouched; `ReplaceInvisible` may evict, but is **refused
> rather than served ruthlessly** — `evictOne()` skips the ruthless pass whenever the caller
> declined to take visible pages (`cascadeBudgetCoordinator.cpp:400`).
>
> Pinned by `CascadeBudgetTest.ReplaceInvisibleTakesColdPagesAndNeverOneOnScreen`
> (`test_cascade_budget_coordinator.cpp:695`) and by the transaction case beneath it: a full
> cache of *cold* pages makes every page a lawful victim, which is the corruption
> `ReplaceInvisible` reintroduces without `AllocationTransaction` immunity. The two mechanisms
> are a pair and neither is optional.
>
> **(b) is therefore not needed and is not planned.** Proactive headroom eviction throws pages
> away on speculation; `ReplaceInvisible` spends the same cold pages only when there is
> something real to put in them.

> **3. The world is infinite and the camera is fast.**

No structure may be sized by the world. Anything indexed by a global grid — the dense page
table, `coarseGroupOf(..., gridX, gridY, gridZ)`, the 28-bit macro index in
`pageIdFeedback.h` — is on the list to die. Residency is keyed by *chunk coordinate*, not
by an index into a finite grid.

> **4. "Voxelization" and "baking" are different words for different things.**

| term | means | produces | owner |
|---|---|---|---|
| **VOXELIZATION** | converting a procedural layer / CSG into discrete stored voxels | density, **at every cascade down to max depth**, written to the layer and to disk in one pass | `OfflineVoxelizer` |
| **BAKING** | generating mesh vertices from density | Marching Cubes triangles | `VoxelBakePipeline` |

Neither word may be used for the other. A voxelization pass writes *all* LODs — the coarse
levels are not a later job and are never re-derived at runtime for a voxelized layer.

> ⚠️ The source does not obey this yet, and the surface is larger than this rule used to
> record. `voxelBakePipeline` and `offlineVoxelizer` are both correctly named; the misuse is
> concentrated in `offlineVoxelizer.h` and in the editor service that drives it. The counted
> list is **"Terminology cleanup"** under Future steps. Renaming is mechanical, touches no
> logic, and is **its own commit** — a rename diff that also moves behaviour is a diff nobody
> can review.

> **5. Coarse density must be filtered, never point-sampled.**

Point-sampled CSG evaluation at a coarse step aliases, and at extreme camera speed the
aliasing crawls. Every coarse page must be the result of a low-pass filter over the density
it represents. How each node type is filtered is settled below.

> **6. COARSE-FIRST ALLOCATION, FINE-FIRST EVICTION.**

One law, two directions, and they are deliberately opposite:

| direction | order | what it protects |
|---|---|---|
| **allocation** | **coarse first** — LOD_max funds before LOD0 | the horizon is covered at *some* resolution before any of it is covered *well* |
| **eviction** | **fine first** — LOD0 goes before LOD1+ | detail is surrendered before coverage is |

High-detail LOD0 receives VRAM **last** and is evicted **first**. Low-detail LOD2 receives
VRAM **first** and is evicted **last**. What is bought is **100% spatial horizon coverage**:
under budget pressure the world gets blurrier, never holier. A hole is a correctness failure;
a coarse chunk is a quality one, and the two are not tradeable against each other.

**This is ONE law over BOTH currencies — density pages and mesh vertices.** The page
coordinator and the mesh budget governor rank by the same key, and neither may be given a
private ranking. Where each half stands:

| | density (`CascadeBudgetCoordinator`) | geometry (`planMeshBudget`) |
|---|---|---|
| **allocation** | **structural** — `requestPage()` ensures LOD_n+1..maxLod parent-first: whole chain or refused | **incidental** — coarse-first holds only by accident of the bake order; see 1g |
| **eviction** | **cascade-major loop present**, but visibility is still the outer key; no distance term | **correct** — cascade-major, visible/invisible inside it, furthest-first as tie-break |

Eviction order, and the contradiction it resolves, is the next section.

---

## Eviction order — and what `residentChildren` is now for

**The contradiction this resolves.** The pyramid was recorded twice, in two different
mechanisms. Rule 1 justified `residentChildren` as the answer to a *topological* paradox — a
parent whose centre is further from the camera than its own children, which a distance-sorted
eviction takes first. Step 3 recorded the same counter as the pyramid's enforcement. Both
readings make it a **permanent eviction-blocking refcount**. It is neither.

> **VICTIM SELECTION IS A LOD-FIRST RADIX SORT.** Primary key: **cascade, finest first** —
> every lawful LOD0 candidate is exhausted before a single LOD1 page is examined, and LOD_max
> is the last thing in the pool to go. Secondary key: **distance**, furthest first, within the
> cascade.

**Distance never crosses a cascade boundary.** That is rule 1's paradox dissolved rather than
refcounted: a parent sorted behind *every* one of its own children by the primary key cannot
be reached before them, whatever their distances are. Leaf-before-parent is a property of the
ORDER.

**So `residentChildren` is redundant as an eviction blocker, and is demoted.** Two jobs
survive, both narrow:

1. **An in-flight transaction boundary guard.** Between "the chain inserted this ancestor"
   and "the child that asked for it finished decoding", the ancestor has no resident children
   yet and is a perfectly lawful victim of the very chain that created it. That window is a
   *transaction* concern — the same one `m_inFlight` and `m_txProtected` answer — not a
   residency invariant.
2. **`releasePage()` refusing to orphan.** An explicit release is not a victim search and is
   ordered by nothing, so the check stays there on its own terms.

`validate()` keeps the counter honest and the counter keeps `validate()` able to detect a
broken pyramid. That is a debug invariant, not a policy input.

> ⚠️ **THE TWO SUBSYSTEMS DO NOT YET AGREE, AND THE DENSITY SIDE IS THE ONE THAT IS WRONG.**
>
> - **Geometry — correct.** `planMeshBudget()` runs the cascade loop OUTERMOST, visible /
>   invisible inside it, furthest-first as the tie-break. 1g records the measurement that
>   forced it: a visibility-major sweep on `Big.scene` at an 85% ceiling took **767 LOD0 runs
>   AND 25 LOD1 group runs** — holes bought while detail was still resident.
> - **Density — inverted, same bug.** `evictOne()` (`cascadeBudgetCoordinator.cpp:391`) runs a
>   whole **invisible** pass across LOD0..requestingLod and only then a **visible** one, so an
>   invisible LOD2 page is taken while a visible LOD0 page still stands. Visibility is the
>   outer key there — exactly the inversion the mesh governor already replaced.
> - **There is no distance term in the density ledger at all.** The secondary key is `c.cursor`
>   sweeping the ring — FIFO-ish rotation, which is what
>   `WithNoVisibilitySignalVictimsStillRotate` pins. Adding distance is not free: an entry has
>   no chunk centre cached, so `PageKey` must be decoded per candidate.
>
> **Reconciling the density side is not urgent while `maxLod == 1`** makes the cascade key
> vacuous — but it must land *with* the coarse-cascade migration rather than after it,
> because that is the change that makes the ordering load-bearing.

> ⚠️ **DO NOT DELETE THE `residentChildren` SKIP IN `findVictim()` YET.** The order closes
> the leaf-before-parent hole only for candidates the scan actually *examines*. A child that
> is **skipped** — immune under a transaction, or visible during a pass that is not taking
> visible pages — leaves the scan free to walk on and reach its parent. That skip window is
> precisely what the counter still guards. Deleting it today fails 3 tests (see step 0), and
> those tests are correct about the code as it stands.

---

## Coarse density: analytic SDF integration

**Resolved.** The circularity recorded here previously — the strict pyramid needs ancestors
before descendants, while downsampling-from-children needs descendants before ancestors —
is answered by not using the children at all. Coarse procedural pages are produced by
**analytic volume integration** of the SDF over each coarse voxel's box: exact coverage,
perfect anti-aliasing, O(1) per voxel, and **nothing needs to be resident**. It is strictly
better than the bounded supersampling previously proposed here, which bought 12 dB for 64x
the samples.

The residency dependency is gone in both directions:

| density | how a coarse page is produced | needs resident |
|---|---|---|
| voxelized layer | decoded from that cascade's own sectors, written by the VOXELIZATION pass | nothing |
| live procedural | analytic integral of the SDF over the coarse voxel box | nothing |

> ⚠️ **THE INTEGRAL DOES NOT COMPOSE, AND MOST OF THIS WORLD IS NOT A PRIMITIVE.** Three
> gaps, and they are the common case rather than the corners:
>
> 1. **Operators.** `integral(min(a,b)) != min(integral(a), integral(b))`. Union, subtract
>    and intersect of two exactly-integrated primitives are not themselves exactly
>    integrable. A tree deeper than one leaf needs an approximation, and the honest one is
>    to integrate per-leaf and accept error at the seams where surfaces meet.
> 2. **The heightfield substrate.** `CSG_OP_PUSH_CANVAS` is `d = p.y - height(x, z)` sampled
>    from the canvas G-buffer — a texture fetch with no closed form. **This is the terrain
>    for most of the world.** The right answer here is not an integral at all: sample the
>    canvas from a MIP LEVEL matched to the cascade's step, which is a correctly pre-filtered
>    height for free and is the same trick the integral is buying elsewhere.
> 3. **Noise.** `rockModifier`'s `noiseFrequency` displacement has no closed-form integral
>    either. Either band-limit the noise per cascade (drop octaves above the step, which is
>    the textbook answer and is nearly free) or supersample that node alone.
>
> **Analytic integration is therefore the leaf-primitive path, not the whole answer.** Plan
> for three filters — analytic for primitives, MIP for the canvas, octave-drop for noise —
> and a supersample fallback for anything a future node type adds. Deciding this per-node
> is what keeps it honest; one global switch cannot be right for all three.

---

## Completed

| Component | Guarantee | State |
|---|---|---|
| `UnifiedPagePool` | One contiguous region of uniform 32 KiB pages behind every cascade. Zero external fragmentation by construction; `badReleases` must stay zero. | **WIRED** — every cascade's density allocation |
| `CascadeBudgetCoordinator` | Sole owner of the `PageKey -> page` ledger. Priority-not-recency eviction, finest-cascade-first victim order, transactional ancestor chains; `residentChildren` is the in-flight guard and the `validate()` invariant, **not** an eviction refcount. | **WIRED for LOD0** — owned by `CoordinatorResidency`, installed by `DensityPager`; see 1b |
| `PingPongMeshCache` | Two linear geometry buffers plus a frame scratch; compaction instead of a free list; handles stable across compaction. O(1) CPU bump reservation, zero CUDA allocations at runtime. | **WIRED** — the engine's ONLY geometry path; `VoxelMeshCache` is deleted |
| `MeshResolution` | Draw resolution over any store: distance-banded LOD choice, coarsening fallback, parent plugs, cross-fade groups, hole accounting. Device-free; holds handles, not offsets. | **WIRED** — owned by `VoxelRenderManager`, published into by the bake |

> ⚠️ **What is still dark is the COARSE half, not the coordinator.** `CoordinatorResidency`
> owns a `CascadeBudgetCoordinator` and `requestPage()` has a real caller
> (`coordinatorResidency.cpp:87`) — but `maxLod` is **1**, so the ledger holds LOD0 only. The
> strict pyramid, the LOD-first victim order and the ancestor chain are all inert until
> `CoarsePager`'s ten arenas migrate. **`MeshBlockAllocator` does NOT die with the geometry
> path** — `VramPacketManager` reuses it for 64-byte packet granules; see 1f.

**Step 0 is done.** `test_cascade_budget_coordinator.cpp` — 24 device-free tests, ctest entry
`CascadeBudget` — covers the `PageKey` algebra, the pyramid, transactional rollback, the
ruthless pass and the directional rule, plus the pool beneath. `adopt(0, n)` needs no card.

The coordinator changed to earn them, and these are the contracts now pinned:

- **`PageKey`** replaces `uint32_t unitIdx`: 20 signed bits each of CX/CY/CZ plus a 4-bit
  cascade. `parentKeyOf()` is an **arithmetic** shift, so chunks -1 and -2 are siblings and
  -1 and 0 are not; a divide would round toward zero and fold geometry across the world axis.
- **`residentChildren`** on every entry. `findVictim()` rejects any entry above zero and
  `releasePage()` refuses a page that still has children rather than orphaning them.
  **Demoted since:** the LOD-first victim order is what guarantees leaf-before-parent (see
  "Eviction order"). The skip stays while `maxLod == 1` makes that order vacuous, and to cover
  the skipped-candidate window; the counter's permanent jobs are the in-flight boundary and
  `validate()`.
- **`requestPage()` is transactional.** Ancestors are ensured parent-first; if any level
  cannot be funded, every page the call inserted is released and the request is `Denied`.
  `m_inFlight` is also the **immunity list** — without it a chain evicts the root it just
  created to pay for the level below, and can never complete on a tight pool.

> **Both rules were mutation-verified.** Deleting the `residentChildren` skip fails 3 tests
> (including the churn, via `validate()`); replacing `unwind()` with a no-op fails the 2
> rollback tests. Neither test passes vacuously.

---

## Current step

### 1a. Wire `UnifiedPagePool` — DONE

LOD0 and all ten coarse cascades draw 32 KiB pages from one `cuMemAlloc` region. Twelve
disjoint allocations became one; page indices are now globally unique across cascades.
`m_lodPools[0]` and `m_coarsePool[lod]` are cached copies of the pool's base, which is what
kept all 29 `base + index * 32768` call sites correct without an edit.

Verified: build clean, 51/51 ctest, and both scene fixtures run headless to exit 0 —
`Big.scene` brings up all 11 cascades from one 576 MiB region with zero errors and draws
`L0:539 L1:313 L2:33` commands, the arena full-and-healthy as before.

**The legacy per-chunk mips were left alone**, as scoped: `m_lodPools[1..2]` at 4096 and 512
bytes a page keep their own allocations.

> ⚠️ **A LOD0 PAGE INDEX ALSO INDEXES THE TWO LEGACY MIP POOLS**, which are sized for
> `maxPages`. A LOD0 page numbered past `maxPages` addresses them out of bounds — real
> corruption, not a refusal. LOD0 therefore claims its whole block from the pool at bring-up
> *before any cascade can draw from it*, which makes `0..maxPages-1` LOD0's by construction
> rather than by the order the pagers happen to start, and there is a hard check that fails
> initialisation loudly if it is ever violated. **This coupling dies with the legacy mips,
> not before.**

### 1b. Coordinator owns LOD0 residency — DONE

`CoordinatorResidency` implements both directions of the handoff — `IArenaResidency` for
arena→coordinator, `ICascadePageOwner` for coordinator→arena — and `DensityPager` installs
it at bring-up. LOD0 eviction ranking, the ruthless pass and visibility are the coordinator's;
`DensityArena` keeps its state machine and answers THE ONE RULE.

**A coordinator page is an arena SLOT, not a device page.** Slot→page stays fixed for life,
which is what keeps a page index out of kernels launched two frames ago and every LOD0 page
inside `0..maxPages-1` where the legacy mips can address it. The coordinator's pool is an
index space adopted at base zero and never dereferenced.

`maxLod` is **1**, so the strict pyramid is inert here and must be: the coarse cascades still
run their own arenas and are not in this ledger. It switches on when they migrate.

**The 1c blocker is fixed**, by the two mechanisms the Lead Architect approved:
`AllocationTransaction` makes an operation's own pages immune while it is still decoding into
them, and `AcquireMode::Opportunistic` stops an unrequested sibling from evicting anything at
all. The corruption is gone — no voxel mismatches, on the 2- and 3-slot fixtures that caught
it.

> ⚠️ **AND A ROTATION BUG THE HANDOFF EXPOSED.** `eraseAt()` is a swap-erase, so the ring's
> LAST entry — the newest — lands in the victim's position. Leaving the cursor *at* that
> position examined the newcomer next, so a burst of acquires ate each new arrival in turn
> and never swept the older residents: the opposite of a rotation, and strictly worse than
> the round robin it replaced. `cursor = (pos + 1) % size` fixes it.
>
> Caught by `RegeneratedEditTest.ADiscardedChunkIsRebuiltByteForByte` — sixteen strangers
> through an eight-slot cache, target still resident afterwards — which is the same test the
> arena's own LRU comment credits with catching this exact failure mode the last time.
> `CascadeBudgetTest.WithNoVisibilitySignalVictimsStillRotate` now pins it on the ledger too.

Verified: 51/51 ctest, both scene fixtures headless to exit 0 with zero errors and zero
ledger desyncs, and draw commands unchanged from the pre-handoff baseline
(`L0:539 L1:313 L2:33`).

**Two tests were rewritten**, both because they asserted pre-law behaviour rather than
because they broke: `ASectorFaultInUnpacksTheWholeNeighbourhood` became
`AFullCacheDropsTheSiblingsItWasNotAskedFor`, and the sculpted-chunk test now faults three
strangers instead of leaning on which victim the ranking picks.

**Still not migrated:** `CoarsePager`'s ten arenas and every `VoxelLayerCache`, both of which
keep the built-in LRU. The layer caches keep it permanently.

### 1d. Cubes mode — RETIRED

`VoxelRenderMode::Cubes` is `RetiredCubes`, its enum value **burned rather than reused** (a
`.scene` on disk may still carry a `0`, and a recycled index produces a plausible picture
instead of a refusal). `toVoxelRenderMode()` maps everything including that `0` to
`SmoothMesh`; the editor mode combo is gone; the cache bring-up ladder is priced in one
currency.

Its shell code went with the storage swap, **except in `MeshResolution`**, which still holds
`shell[]`, `m_shellDrawLists` and `m_drawnInstances` as unreachable members. That residual is
enumerated under 1f and is the last thing Cubes leaves behind.

### 1e. The single-tick bake contract — RULED, not yet implemented

The mechanics, as approved:

- **`reserveScratch` is an O(1) CPU bump pointer.** No `cuMemAlloc`, no `cudaMalloc` — an
  offset into one pre-allocated scratch arena. **Verified against the implementation:** zero
  allocation calls across `appendMesh` / `promoteScratch` / `compactAndSwap` / `beginFrame` /
  `invalidateMesh` / `publishTable`, and `appendMesh` is literally `m_scratchHead += count`.
- **Estimate computes counts only** and allocates nothing.
- **Mesh reserves and writes in the same tick**, MC dispatched straight into
  `PendingMesh::writeAddress`.
- **Phase 3 promotes** on the same stream, and `beginFrame()` rewinds the bump pointer.

The bake already acquires and dispatches inside one call (`voxelBakePipeline.cpp:986` and
`:1040` are both in the Estimating to Meshing transition), so the reservation moves cleanly.
What does *not* fit today is `publish()`, which lands a tick or more later when the meshing
event fires — under a per-frame scratch the promotion must happen in the tick that wrote it,
so the stream ordering between the MC kernel and the promote copy has to be explicit rather
than incidental.

> WARNING: **PHASE 3 IS NOT A FULL A-to-B COPY EVERY FRAME.** The ruling describes surviving
> chunks from A plus new scratch being copied into B every frame. The implementation appends
> scratch into the ACTIVE buffer with one copy and compacts to the passive buffer only when
> dead weight has accumulated (`shouldCompact()`). Same guarantees — dense, unfragmented,
> zero runtime allocation — at a fraction of the bandwidth: a full A-to-B copy of a 500 MiB
> live set at 60 Hz is 30 GB/s spent moving data that did not change. The lazy form is what
> is built and device-tested; flag it if the every-frame form was meant literally.

### 1f. The split — DONE

`VoxelMeshCache` is gone. Storage is `PingPongMeshCache`, draw resolution is
`MeshResolution`, and the two meet only through `MeshRun`.

**1. Extract `MeshResolution` — DONE.** Records, `buildDrawLists()` and the coarse descent,
the `DrawLabel` classification, the cross-fade groups, plug and hole accounting, and the
budget governor's decision half. Device-free.

**2. Re-point it at `PingPongMeshCache` — DONE.** Single-tick bake: `beginFrame()` rewinds
the scratch, `appendMesh()` is an O(1) bump with no driver call, Marching Cubes writes
straight to `PendingMesh::writeAddress`, and `promoteThisTick()` promotes on the same stream.
`cuMemAlloc`/`cuMemFree` appear in `initialize()`/`destroy()` only.

> **A RECORD MAY NOT STORE AN OFFSET.** `compactAndSwap()` relocates every live block, so a
> `firstVertex` captured at publish time is wrong the moment a compaction runs. The record
> stores the HANDLE; `IMeshRunSource::resolveRun()` resolves it at list-build time. Three
> tests had to move to `resolveRun()` to keep meaning anything — reading an offset off a
> record now reads zero, which is the mistake made impossible to write by accident.

**3. The purge — DONE, with one correction.**

`voxelMeshCache.h/.cpp` deleted (1,532 lines), and with it the bake's dual-store scaffolding,
`PendingChunkMesh`, the deferred-free queue, and the Cubes stage inside `VoxelBakePipeline`
(`dispatchShellCount`, `dispatchShellPack`, eight per-slot device buffers, the shell warmup
and the shell half of the estimate readback).

> ⚠️ **`MeshBlockAllocator` DOES NOT DELETE, and the earlier note here was wrong.**
> `VramPacketManager` reuses it for 64-byte packet granules and says so in its own header —
> the segregated free lists, the measured 1.09x internal fragmentation and the unit tests
> were the reason it was reused rather than rewritten. Deleting it takes out the VRAM packet
> tier. It stays, with its 11-case suite.

> ⚠️ **AND THE CUBES STAGE'S THREE BACKWARD RESIDENCY NEIGHBOURS DO NOT DELETE EITHER.**
> Marching Cubes reads forward only, so `gx-1 / gy-1 / gz-1` look like pure Cubes debris.
> They are not: pinning them faults them into the arena, which announces them as chunks with
> new density, which is what queues them to be meshed at all. Removing them took `Big.scene`
> from 2,118 resident chunks to 1,288. That coupling is the ghost-neighbour cascade and is a
> bug in its own right — coverage must not depend on a residency side effect — but it is
> load-bearing until the priming path announces those chunks deliberately.

> ⚠️ **THE PURGE STOPPED AT `VoxelBakePipeline` — `MeshResolution` STILL CARRIES THE SHELL.**
> Step 3 deleted the store and the bake's Cubes stage, but the draw-resolution layer kept its
> shell half, and it is now unreachable code holding a `SVO_MAX_LODS` array in **every**
> record. Explicit outstanding scope, enumerated so nothing is left half-deleted:
>
> | what | where |
> |---|---|
> | **`MeshRun shell[SVO_MAX_LODS]` in BOTH record structs** | `meshResolution.h:71`, `:96` |
> | the `shell` term in `hasAnyRun()` | `meshResolution.h:85` |
> | **`m_shellDrawLists[SVO_MAX_LODS]`** + accessor `shellDrawList()` | `meshResolution.h:437`, `:334` |
> | **`m_drawnInstances[SVO_MAX_LODS]`** + accessor `drawnInstances()` | `meshResolution.h:438`, `:335` |
> | `struct ShellDrawItem`, and `DrawItem::shell` | `meshResolution.h:149`, `:136` |
> | every `ShellDrawItem` producer and the shell half of the release contract | `meshResolution.cpp` — `buildDrawLists()`, `evict()`, `enforceBudget()` (32 `shell` mentions) |
>
> **Verified self-contained:** no `shellDrawList` / `drawnInstances` / `ShellDrawItem` reader
> exists outside `meshResolution.*`. The `shell` in `voxelEncoder` is the encoder's
> solid-touching-air mask and is unrelated — do not let a grep conflate them.

> ⚠️ **THE SHELL PURGE DELETES ONE HALF OF THE RELEASE-ORDER CONTRACT, NOT THE CONTRACT.**
> "Every mesh run before any shell run" goes vacuous once no shell run exists — but the mesh
> runs must still be released in their existing relative order, because a segregated free list
> handed its blocks back in a different order hands different offsets out afterwards.
> **Delete the shell loop, not the ordering.**

**`smoothPool` is NOT purged.** It spans `engineConfig`'s `smoothPoolMB` and
`smoothPoolFloorFor()`, `VramBudgetManager`, `extractSmoothMesh()` and the draw pass's
immediate-mode branch. It is its own change and was not started.

---

### 1g. Hard LOD priority — the coarse-to-fine geometry mirror

**The law:** the geometry cache mirrors the density path's coarse-to-fine priority. Spatial
COVERAGE outranks local DETAIL, because the two fail in different currencies — losing a LOD0
run is one blurry close-up a coarser cascade still covers, losing a LOD1 group run is a hole
under every chunk of that group at once.

**Implemented in `planMeshBudget()`: THE CASCADE IS THE OUTER KEY.** Every run at cascade l
is surrendered — invisible first, then visible — before a single run at l+1 is considered.
RULE A is the INNER key, not the outer one, and that inversion is what was wrong before.

`MeshBudgetCandidate::drawableMask` guards the separate DEMOTION stage: under a coarse grid a
group's run belongs to its ANCHOR, so "stop one short of the coarsest run the chunk holds"
silently became wrong — it would demote a chunk out of cascade 0 and leave it holding runs it
may not issue. Demotion now stops one short of the coarsest run the chunk may actually DRAW.

**`test_mesh_eviction_governor.cpp`, ctest entry `MeshEvictionGovernor`** — 6 device-free
cases over a 16x1x16 world with detail on every chunk and coverage on the group anchors. It
does not use the headless editor deliberately: RULE A visibility comes from the PageID
readback, which reports a handful of chunks or none on a static camera, so "every chunk is
invisible" and the ranking is untestable there. `setVisibleChunks()` is the mock feedback.

> **FIVE OF THE SIX PASSED BEFORE THE IMPLEMENTATION, AND THAT WAS THE USEFUL RESULT.** An
> ordering that merely puts coverage last *within* each visibility class satisfies all of
> them. `VisibleDetailIsSurrenderedBeforeInvisibleCoverage` is the one that does not: its
> shortfall is larger than all the invisible detail and smaller than all the detail, so
> paying it forces the choice between visible LOD0 and invisible LOD1. It failed with half
> the LOD1 and half the LOD2 coverage surrendered. That case is the suite.

`MeshBudgetVisibility.TheVisibleSetIsReachedIntoOnlyWhenNothingElseIsLeft` **inverted rather
than becoming irrelevant** and was rewritten, not deleted: RULE B still holds *inside* a
cascade, and the plan's cascade order is now asserted alongside it.

> ⚠️ **THE GOVERNOR IS IMPLEMENTED AND TESTED BUT IS NOT CALLED FROM THE FRAME, AND THE
> REASON IS MEASURED.** `VoxelRenderManager::enforceGeometryBudget()` exists and is correct;
> the call site is commented out. With the readback reporting near-nothing on a static
> camera, every chunk ranks invisible, the first sweep walks the WHOLE cache, and the bake
> re-makes what was just taken. Measured on `Big.scene` at an 85% ceiling: the drawn set
> collapsed from `[L0:540 L1:306 L2:33]` to `[L0:5 L1:28 L2:88]`, the resident set fell from
> 2,118 chunks to 1,440, and the governor's own take grew every heartbeat instead of
> settling. **Enabling it needs the feedback loop to answer for a static camera, and the bake
> to stop re-queueing what the governor just declined to keep.** Neither is done.

**What the refusals actually were.** Step 2 recorded that refusals "land on far-field
cascades". That was an inference from the drawn picture being unchanged, and it was wrong.
Instrumented per cascade, `Big.scene` reports `L0:153` — **every refusal is cascade 0**. The
law was already being satisfied, by accident of the coarse-first bake order rather than by
construction. `promoteRefusalsByLod` / `scratchRefusalsByLod` and the heartbeat's
`REFUSED by cascade` line are what make that checkable instead of assumed.

> ⚠️ **A COARSE-FIRST PROMOTION ORDER WAS BUILT AND REVERTED.** Accepting the tick's scratch
> by cascade instead of as a prefix would make the guarantee structural rather than
> incidental. It was written, it regressed `Big.scene`, and the cause was not found by
> inspection — so it was reverted rather than shipped. `promoteScratch()` is the proven
> prefix form. The mechanism is still worth having and needs a device-free test of its own.

**Verified:** 51/51 ctest (`ExclusiveCache` retired with its subject, `MeshEvictionGovernor`
added), both fixtures headless to exit 0 with zero errors, and `Untitled.scene` reproduces
its recorded baseline exactly — `760 chunks, [L0:290 L1:96]`, `381 exact, 5 coarser, 0
plugged, 66 HOLES`.

### 2. Spatial hash page table

The dense global page table is dead — it cannot exist for an infinite world, and even for a
bounded 64 km one it cost 558 MiB of which 87.5% stored "empty" (see Corrections). It is
replaced by a single GPU `StructuredBuffer` holding **only resident pages**.

- **Key** `uint64`: 20 signed bits each of CX, CY, CZ plus a 4-bit LOD = 64 bits exactly.
  That is ±524,288 chunks = **±16,777 km** per axis at 32 m chunks. Truly unbounded play
  beyond that needs a floating origin rebase, which is out of scope here but must not be
  designed out.
- **Value** `uint32`: `[20 bits page index | 4 bits source LOD | 8 bits zero]`. The high
  byte stays zero for a resident cell, so every value sits below `SVO_PAGE_L2_AVAILABLE`
  and all five sentinels plus `svoPageIsResident()` survive untouched.
- **Layout**: two parallel arrays (`uint64 keys[]`, `uint32 values[]`), 12 B per slot, open
  addressed with linear probing at load factor 0.5.

**Size**: 32,768 resident pages → 65,536 slots → **768 KiB**. At a 2 GiB pool it is 1.5 MiB.
Comfortably inside the <2 MB budget, and **744x smaller than the dense table it replaces**.

> ⚠️ **The key must be stored, not just hashed.** An open-addressed probe that cannot
> verify the full key returns another chunk's page on a collision. That is misplaced
> geometry appearing minutes later with nothing connecting it to the cause — the failure
> class `coarsePageSpace.h` exists to prevent. The 8 bytes are not optional.

**Rebuild, do not mutate.** The table is a pure function of the coordinator's ledger, so it
is rebuilt from scratch each frame in Phase 1 after every residency change: one kernel,
32K threads, `atomicCAS` insert. This removes deletion and therefore tombstones entirely —
eviction churn would otherwise degrade probe length every frame — and it makes the table
read-only for Phases 2 and 3 by construction. Cost is one clear plus 32K atomics.

> ⚠️ **The Phase 1 pointer broadcast is dead, and the hash table is what kills it.** A
> sparse table has no empty descendant cells to broadcast into, and inserting real entries
> for every covered descendant is catastrophic — one LOD6 page covers 262,144 LOD0 chunks.
> **The replacement is an ancestor walk at lookup**: probe `(cx, cy, cz, 0)`; on miss probe
> `(cx>>1, cy>>1, cz>>1, 1)`; continue to maxLod. The strict pyramid guarantees termination.
> Worst case is maxLod probes, typical is one — and it needs no fill pass and no Phase 1
> barrier at all, which is strictly simpler than what it replaces.

### 3. Strict MIP pyramid via LOD-first victim order

> The finest cascade holding a lawful candidate is exhausted before the next coarser one is
> examined.

**Leaf-before-parent is a property of the victim ORDER, not of a refcount** — see "Eviction
order" for the resolution, and for what `residentChildren` is demoted to. This step is
therefore *making that order load-bearing in a live multi-cascade ledger*, not adding a
mechanism: the cascade-major loop is already in `findVictim()` and is inert while
`maxLod == 1`. It is the density-side mirror of 1g.

Two rules stay alongside it and neither is subsumed:

- **The directional rule** (`victim.lod <= requestingLod`) prevents the bake-evict loop, is
  cheaper than the scan, and is re-checked after the search as an assertion — `mayEvictFor()`
  logs and refuses rather than trusting the ordering.
- **`residentChildren == 0`**, as the in-flight boundary guard.

> ⚠️ **NEITHER THE DIRECTIONAL RULE NOR THE ORDER IS SUFFICIENT ALONE.**
> `victim.lod <= requestingLod` permits a LOD5 request to evict a LOD5 page whose LOD4 child
> is resident — a hole in the middle of the pyramid, and a broken ancestor chain for that
> child. The LOD-first order closes it only because the LOD4 child is examined and taken
> first; if the child is **skipped** — transaction-immune, or visible in a pass not taking
> visible pages — the scan walks on and reaches the parent anyway. That is the residual the
> counter still covers, and it is why the demotion is to "in-flight guard" and not to
> "delete".

> ⚠️ **AND THE VISIBILITY KEY IS STILL OUTSIDE THE CASCADE KEY HERE.** `evictOne()` sweeps
> invisible-across-all-cascades before visible-at-any-cascade — the inversion 1g measured and
> replaced on the geometry side. Reconciling the two rankings under rule 6 lands with this
> step, not after it.

`requestPage()` becomes a chain operation: a LOD_n request first ensures LOD_n+1..maxLod are
resident, incrementing `residentChildren` on each ancestor, and either the whole chain
succeeds or it is **rolled back and refused**. A partial chain is the one state the ancestor
walk cannot read.

**Cost**: ~14.3% ancestor overhead on the page budget for a dense resident subtree (the
series `1 + 1/8 + 1/64 + ... = 8/7`), plus a permanently-resident root set.

### 4. Filtered coarse density

Per "Coarse density: analytic SDF integration" above. Per-node, not one global switch:
- Leaf SDF primitives gain a closed-form volume integral over the coarse voxel box.
- `CSG_OP_PUSH_CANVAS` samples the canvas at a MIP level matched to the cascade step.
- Noise nodes drop octaves above the step.
- `csg_eval_chunk_kernel` takes the cascade's world step so each node can filter itself.
- The voxelized branch (`decodeGroup()`) is unchanged — it already reads correctly filtered
  data written by the VOXELIZATION pass.

### 5. Procedural bootstrap — breaking the visibility catch-22

Visibility dictatorship has a hole at the moment geometry is created: **screen-space
`PageIdFeedback` only reports chunks that put a pixel on screen, and un-meshed geometry
draws no pixels.** Newly spawned procedural geometry therefore requests nothing, is never
paged, is never meshed, and stays invisible forever. The loop cannot start itself.

The primer, run once at spawn:

1. Project the new geometry's bounding box to the screen.
2. Pick the cascade at which the chunk covers roughly **64 texels** of the PageID buffer —
   coarse enough to be one page, fine enough that the feedback loop can see it next frame.
3. Synchronously `requestPage()` that key (which brings its whole ancestor chain).
4. Evaluate density analytically — the integral path above, which needs nothing resident.
5. **Bake** it (Marching Cubes; see the terminology rule) and inject into
   `PingPongMeshCache`.

From the next frame the chunk draws pixels, the feedback reports it, and ordinary visibility
dictatorship refines it. The primer never runs again for that geometry.

> ⚠️ **This is the one sanctioned synchronous path, and it must stay bounded.** It runs
> inside PHASE 1, it allocates, and it can therefore evict — so a spawn storm is a
> stall *and* a residency spike. Cap primers per tick and queue the overflow; a hundred
> objects spawning in one frame must degrade to "some appear next frame" rather than to a
> frame-time cliff.

> ⚠️ **64 texels is a target, not a guarantee, and the failure directions are not
> symmetric.** Too coarse and the chunk is one page covering far more world than the object,
> priming residency for a region nothing asked for. Too fine and the primer allocates a deep
> ancestor chain for something that may be a dot on screen. Clamp the computed cascade to
> the chain's range and log when the clamp fires — a primer that always clamps means the
> texel target is wrong for that content scale.

### 6. Sparse sub-chunk meshing

When the mesher's ancestor walk returns a coarser source LOD than requested, it generates a
sparse vertex grid at the source's native resolution, geometrically clamped into the
requested region. **No trilinear filtering** — a filtered fetch invents density between
coarse samples and produces a surface the coarse page's own refill will not reproduce.

Seam stitching between a sparse sub-chunk and a native LOD0 neighbour is **unsolved and must
be designed before this is written.** Zero-pinning breaks a tested vertex-count invariant
and re-baking seams doubles LOD0 volume, so neither obvious fix is free.

---

## Wiring plan — step 1 in detail

**The fact that makes this cheap:** `UnifiedPagePool::pageAddress(i)` is `base + i * 32768`,
and every existing caller already computes `getVoxelPool(0) + index * SVO_PAGE_VOXELS`. The
arithmetic is *identical*. All 26 `getVoxelPool()` sites across 9 files and the 3
`getCoarsePool()` sites need **no edit**, provided their indices come from the unified pool.
The refactor is at the allocation sites, not the consumption sites.

> ⚠️ **`m_lodPools[1..2]` do not move.** They are the legacy per-chunk mips at 16³/8³ —
> `getLodPageBytes()` gives 4096 and 512 bytes. Only index 0 has the 32 KiB stride. Folding
> them into a uniform-32-KiB pool wastes 8x and 64x.

### What moves

| today | after |
|---|---|
| `m_lodPools[0]`, `cuMemAlloc` at `svoManager.cpp:39` | `UnifiedPagePool`, cascade 0 |
| `m_coarsePool[lod]`, `cuMemAlloc` at `svoManager.cpp:544` | `UnifiedPagePool`, cascades 1..max |
| `m_coarseNextPage[lod]` bump allocator | `CascadeBudgetCoordinator::requestPage()` |
| `DensityPager::m_slotPages[slot]` | written from `requestPage(0, key)` |
| `CoarsePager::m_slotPages[lod][slot]` | written from `requestPage(lod, key)` |
| `m_lodPools[1..2]`, `m_devicePageTable`, `m_coarseDeviceTable[]` | unchanged in this step |

### Order

1. `SvoManager` owns the pool and the coordinator — that is where the VRAM lives today, so
   ownership does not move.
2. `getVoxelPool(0)` and `getCoarsePool(lod)` both return `m_unifiedPool.base()`. This is
   the step that makes the 29 call sites correct without touching them.
3. `DensityArena` delegates slot→page and keeps everything else. The coordinator replaces
   its *slot allocation and eviction ranking only*; its dirty/edited/generation/encode
   state machine is orthogonal, is what 48 tests cover, and must not move in the same
   change.
4. `DensityPager` and `CoarsePager` implement `ICascadePageOwner`.
5. Delete the replaced allocations and their `cuMemFree` partners.
6. Verification is the existing suite. `DensityPager`, `DensityArena`, `CoarseDraw`,
   `PacketVram` and `VoxelBakePaged` notice a page-index regression first.

### ~~Required change to `CascadeBudgetCoordinator`~~ — DONE

The ledger is keyed on `PageKey` and the pyramid is enforced by `residentChildren`; see
"Completed". The `uint32 unitIdx` form is gone, so no call site written during the wiring
will have to be revisited for it.

---

## Paused — the Autonomous Brush Manager

Paused at this pivot. `autonomousBrushManager.h` exists — the interface is designed,
including the four-source fetch, the stroke lifecycle and the `PingPongMeshCache` hand-off.
There is no `.cpp`, and the header is in no source list, so none of it compiles yet.

Order of work when it resumes: read path → mutate + inject → deferred persistence → purge
`ResidencyMode::Forced` (the enum member, `flushDirtyForSpace()`'s forced-retry branch,
`ignoreLock`, `forcedEvictions`, and `RockModifierSystem::materialise()`'s pager branch).

**Open questions, both still live:**

- A coarse cascade page is a lookup, not a downsample. Downsampling an edit into a resident
  coarse page produces a value that cascade's own refill will not reproduce: the next
  `fillGroup()` re-evaluates the CSG stack, which has never heard of the stroke, and the
  page silently reverts. **Injecting into coarse pages without also banking the coarse
  result to that cascade's sector store is a stroke that vanishes when the camera flies away
  and back.**
- After the ancestor walk, a LOD0 lookup may return a *coarser* page shared with up to 63
  other chunks at LOD2, or 262,143 at LOD6. Injecting a stroke through that pointer writes
  one chunk's edit into every chunk sharing the page. **The ABM must inject only where the
  returned source LOD equals the level it asked for.**

---

## Future steps

**Temporal barriers.** Replace the per-chunk pin discipline on the edit path. The ABM holds
no pins by design, so what protects a page mid-injection is a frame ordering rather than a
refcount. Blocked on: the ABM's injection point being a single known phase of the tick.

**Snapshot mechanism for `VoxelBake`.** The offline bake runs synchronously on private
scratch on a worker thread, and an edit landing mid-bake produces a container from before
the stroke that is written after it. A generation counter on the source density, checked at
re-encode, closes it. Blocked on: nothing.

**Feedback wire format.** `pageIdFeedback.h` packs a 28-bit macro index — a finite-grid
index that cannot address an infinite world. The feedback pass must send chunk coordinates
or a hash key instead. Blocked on: the hash table's key format, which it should share.

**Terminology cleanup — "bake" → "voxelize".** Mechanical, no behaviour, **its own commit**.
Rule 4 says the two words name different jobs; these symbols use the mesh word for the
density job. Counted across `src/` and `tests/`:

| symbol | occurrences | becomes |
|---|---|---|
| `OfflineBakeResult` | 36 | `OfflineVoxelizeResult` |
| `bakeLayer()` | 17 | `voxelizeLayer()` |
| `bakedUuid` | 16 | `voxelizedUuid` |
| `OfflineBakeRequest` | 13 | `OfflineVoxelizeRequest` |
| `installBake()` | 8 | `installVoxelize()` |
| `BakedSector` | 8 | `VoxelizedSector` |
| `BakeControl` | 6 | `VoxelizeControl` |
| `OfflineBakeStats` | 3 | `OfflineVoxelizeStats` |
| `voxelBakeService.{h,cpp}` | file pair | `voxelizeService.{h,cpp}` (+ its `ProjectSources.cmake` entry) |

plus `offlineVoxelizer.h`'s header prose, which says "bake" ~30 times for voxelization, and
`VoxelBakeAutoStart` with the `EditorRunOptions` fields it mirrors — which arm
`--voxelize-layer`, and so are misnamed at the command line too.

> ⚠️ **`VoxelBakePipeline` AND `m_bakePipeline` (18 occurrences) ARE CORRECT AND MUST NOT BE
> RENAMED.** They generate Marching Cubes vertices, which is exactly what "bake" means under
> rule 4. A tree-wide search-and-replace gets this wrong; the rename is per-symbol, from the
> table above and nothing else.

> ⚠️ **`bakeSpansTicks` DOES NOT EXIST IN THE TREE.** Rule 4 cited it as evidence from the
> day it was written; the only occurrence anywhere was the citation itself. The nearest real
> thing is the mesh bake's cross-tick contract — Estimate and Mesh landing ≥1 tick apart —
> which is correctly named under rule 4 and stays. Nothing to rename: the citation is removed
> rather than acted on.

Blocked on: nothing. Must NOT ride along with the `MeshResolution` shell purge — a rename
mixed into a deletion is a diff nobody can review.

### Legacy test purges

> ⚠️ **The `VoxelMeshCache` half is DONE; the density half is not.** `workingSetLockTicks`
> is still `2` by default (`densityArena.h:173`, read at `:869`) and `lastSeenTick` is still
> the arena's victim ranking, so every `test_density_arena.cpp` list below still covers code
> that runs. Deleting those tests before the coarse migration lands removes the only coverage
> of a live mechanism. **Each list is executed in the same change that retires the mechanism
> it covers.**

`test_density_arena.cpp` — **delete** (5): `TheColdestChunkIsEvictedFirst` (:823) and
`ASeenChunkOutlivesEveryChunkAcquiredAfterIt` (:840) rank by `lastSeenTick`;
`GoingColdDoesNotEvictAnything` (:864) is meaningless with no heat metric;
`TheLockExpiresOnceTheChunkStopsBeingSeen` (:974) and `AcquiringAndWritingDoNotLockASlot`
(:1017) assert `workingSetLockTicks`.

`test_density_arena.cpp` — **rewrite, do not delete** (2). Both *invert* under ruthless
eviction rather than becoming irrelevant: `AVisibleChunkIsNotEvenACandidate` (:929) — a
visible chunk becomes the last resort, not ineligible — and
`AnArenaFullOfVisibleChunksRefusesRatherThanThrashes` (:951). Both map onto
`CascadeBudgetStats::ruthless[]`.

`test_density_arena.cpp` — **already correct, keep** (3):
`WithNoVisibilitySignalVictimsStillRotate` (:888) is the FIFO rotation the new policy keeps;
`TheEditPathMayTakeAVisibleChunk` (:998) is THE ONE RULE;
`TheVictimSearchWalksAFewNodesAndNotTheWholeArena` (:1054) maps to `scanSteps`.

`test_mesh_cache.cpp` — **DONE, and the plan recorded here was wrong twice.** The suite is
now 48 cases: `VoxelBakePipelineTest` 26, `MeshBlockAllocator` 7, `VoxelBakePagedTest` 6,
`MeshCacheEmptyMemo` 4, `ChunkBoundaryPaddingTest` 2, `VoxelizedGeometryTest` 2,
`StarvedMeshPoolTest` 1. `CacheRebuild`, `MeshOnlyCache` and `CubesOnlyCache` are gone with
their subject. **The `MeshBlockAllocator` cases did NOT die** — `VramPacketManager` reuses the
allocator, so its suite stays permanently (see 1f). The `VoxelBakePipeline` cases did survive
as predicted, apart from the three that had to move to `resolveRun()`.

`test_editor_rock_world.cpp`, `test_density_pager.cpp` — both assert `ResidencyMode::Forced`
semantics and must be rewritten against the injection path, not merely re-filtered.

Every retired suite must have its `add_test()` entry removed in the same change. A
`--gtest_filter` that no longer matches a fixture leaves the suite dark rather than failing.

---

## Corrections to earlier assumptions

Recorded because acting on the original wording produces working code that is wrong.

- **The dense indirection texture was costed and rejected.** 64 km x 64 km x 1 km at 1 m
  voxels is a 2000 x 32 x 2000 chunk grid: 146,286,243 cells across LOD0..LOD6 at 4 bytes =
  **558.04 MiB**, of which LOD0 alone is 488.28 MiB. Against a 32,768-page pool at most
  **0.0256%** of cells can be non-empty. Superseded by the spatial hash table at 768 KiB.
- **L2 is host RAM, not VRAM.** `BitstreamArena` is a pooled host-memory blob store; a
  "direct fetch from L2" is a host-to-device upload of a container, then a decode. There is
  no VRAM-resident compressed tier to read from.
- **There is no fourth source, there are four.** Durable store, L2 sector store, layer file,
  and — for a chunk never encoded at all — the CSG regenerator. A purely procedural chunk
  under the brush has no bitstream anywhere, and treating a `get()` miss as "empty" writes
  air where the terrain was.
- **Two different things are called "downsample".** The legacy per-chunk mip chain
  (32³→16³→8³, `generate_brick_mip_kernel`, `SVO_LEGACY_LODS = 3`) lives inside one macro
  chunk and must be refreshed after any density write. The cascade chain (LOD1..LOD10,
  `SVO_MAX_LODS = 11`) is a different structure over 2^lod-chunk groups. Conflating them
  produces a chunk that is correct up close and wrong at distance.

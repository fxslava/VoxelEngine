# 13 — Sector-granularity streaming: the unified pager, the index pool, the two queues

> **STATUS: PHASES 2 AND 3 LANDED AND NOW WIRED. PHASE 1.1 STILL A PROPOSAL.**
>
> * **Phase 3 — the keys: landed and WIRED.** `sweepDirtyZones()` builds its queue with
>   `makeAdditionKey` and orders it with `radixSortStreamKeys`. The distance-first
>   comparator §3 warned about is gone and its comment is rewritten, not merely deleted.
>   The ordering is asserted by `VistaMipGuaranteeTest`, which carries a **negative
>   control**: the old comparator is shown to break the parent-before-child invariant, so
>   an accidentally-unsorted queue cannot pass.
> * **Phase 2 — the index pool: landed, tested, still not the UDC's addressing.**
>   `SectorIndexPoolTest` had **no `add_test()` at all** and was dark under ctest until
>   now; it is registered. Wiring it behind `ToroidalPageCache` (step 3 of §4.4) has not
>   been done — the toroidal table is still the addressing.
> * **The reader merge (§4.3): landed.** `ToroidalPageCache::findChunk()` is the one
>   streamed read, returning `Page` / `Hole` / `Outside`. Both pagers call it and neither
>   re-derives the classification. LOD0 gained `streamOutside`, which it never had.
> * **The dual path (§1.1's RAW question): ANSWERED, and the answer is "the tier is not
>   the only source".** A layer's storage mode routes it. See §5 below.
> * **Residency dispatch: batched.** Grants accumulate and are issued as one kernel launch
>   plus one table upload per cascade. Measured on `voxelized_rebake.scene`: 9437 pages in
>   67 launches (141 per launch), 150 table flushes where there were 9437.
> * **Phase 1.1 — the bitstream tier: still a proposal.** §1 stands as written.
>
> Provenance: read against `develop` at `bb3078e`; the status above reflects work on top of
> it. Byte figures marked *(quoted)* are reproduced from source comments with their
> attribution, not re-measured here.

---

## 0 — What the code actually looks like first

Three things about the current shape change what the overhaul has to do. None of them
invalidates the plan; two of them make it smaller than it sounds and one makes it larger.

### 0.1 The pagers do not unpack anything

`StreamingManager` already owns **all** disk I/O, staging, VRAM upload and decode, on its
own stream and the I/O pool's own threads. `DensityPager` and `CoarsePager` are *readers*:
`makeResident()` looks a unit up in the toroidal cube and either copies 32 KiB VRAM→VRAM
into an SVO arena slot or returns `Missing`.

So "consolidate `DensityPager` and `CoarsePager` into a single Sector Pager whose job is to
unpack sectors" is **two different merges**, and only one of them is a merge:

* the **unpack loop** is already unified — it is `StreamingManager::{sweepDirtyZones,
  serviceDecodes, decodeSector}`. It moves, it does not merge.
* the **reader half** of the two pagers genuinely duplicates. That is the merge.

### 0.2 `VoxelLayerCache` is not on the streaming path, and cannot just be deleted

It shares a header with `ToroidalPageCache`, which is almost certainly why it reads as part
of the streaming stack. It is not. Its one functional consumer is `DensityCompositor`
([densityCompositor.cpp:119](../../src/compute/svo/densityCompositor.cpp:119)) via
`VoxelLayer::cache().acquire()` — the **composer** path, which serves the two things a bake
cannot contain: a post-bake edit, and a live CSG tree in a world that was never baked.

Deleting `VoxelLayerCache` therefore does not remove a duplicate pager. It removes the
composer's density source, and the composer has to be given another one — or removed — in
the same change. This is the one place the plan is bigger than stated, and it is a
correctness cliff rather than a cost: `DensityPager::makeResidentComposed()` is also how an
edit gets a `Cleared` page to be *written into*.

### 0.3 The UDC is already sector-granular on fill

`ToroidalPageCache::claimSector()` already binds all 64 destinations of a sector from one
occupancy mask, in the ascending slot order `SectorDecodeRequest::pageIndices` requires.
What is per-chunk is **lookup** and **slot ownership**, not the transfer.

So Phase 2 is precisely: *toroidal addressing → pooled addressing*. Which is worth being
explicit about, because the toroidal table already provides the property Phase 2 is
motivated by:

| | toroidal (today) | pooled (proposed) |
|---|---|---|
| lookup | 3 modulos + 1 compare, no map | 1 hash probe |
| index stability for survivors | yes, by construction | yes, by construction |
| capacity | exactly `dim³` cells | a VRAM budget |
| cell outside the window | **unaddressable** | holdable |
| cascades sharing a budget | no | yes |
| sparse sector | unwritten chunks stay unbound | needs an explicit occupancy mask |

Index stability is *not* what pooling buys — that was already free. What it buys is the
bottom four rows: the camera turning back becomes a decode instead of a disk read, and a
cascade that needs more slots can take them from one that needs fewer. That is a real win
and it is the reason to pay the hash probe. It should be paid deliberately.

---

## 1 — Phase 1: the bitstream tier (proposal)

### 1.1 The semantic change is bigger than the allocator change

Today `GpuBitstreamCache` is a **cache**: a miss costs a disk read, nothing more. The
proposal makes the unified pager unpack *directly from it*, which makes it a **staging
tier** — a miss is then not recoverable by re-reading, it is a stall or a hole. That, not
the bump allocator, is why the worst case has to fit.

Consequences, in order of how much they bite:

1. **RAW containers have no VRAM path at all.** `decodeSector()` refuses to upload them
   (`containerFormat(...) == VOXEL_FORMAT_RAW`) because the device decode kernel cannot
   parse a RAW table of contents. Either RAW gains a device path, or the pager keeps a host
   fallback and the tier is *not* the only source. Pick one explicitly.
2. **Sizing.** At the shipping window (dim 16 units → 4 sectors/axis → 64 cells/cascade) an
   uncapped 11-cascade budget is 704 containers. At the measured full-sector size of
   ~745 KiB *(quoted, streamingManager.h)* that is **~512 MiB**; with the per-cascade world
   cap that already exists in `dimFor()` it tracks the UDC at roughly `745 KiB / 2 MiB` ≈
   **36% of decoded bytes** — about 195 MiB against the 540 MiB UDC figure *(quoted,
   coarsePageSpace.h)*. Today's default is 128 MiB, deliberately oversubscribed.
3. **What is deleted with the ring**: the bump cursor and `retirePassed()`, `wraps`, the
   double-buffered `m_indirect` + `m_front` flip, `beginCompaction`/`pollCompaction`/
   `abortCompaction`, and `compactionBudgetBytes`. All of it exists to defragment
   variable-length regions. Fixed sector slots have nothing to fragment.
4. **What survives**: the store tag in the high half of the cache key
   (`makeBitstreamCacheKey`). Two layers' sector keys are the same numbers, and folding them
   would have one serve the other's density. Keep it injective.

### 1.2 The allocator, once the ring is gone

Same shape as `SectorIndexPool`, and for the same reason — but sized in **bytes per slot**,
not pages, because a container is variable-length. Two options, and the second is the one
that matches "guarantee the worst case fits":

* variable-length slots + a free-list → back to fragmentation, which is what we are leaving;
* **fixed slots at the worst-case container size** → trivially non-fragmenting, wastes the
  difference on sparse sectors, and makes `find` the same O(1) probe as the UDC's.

The second wastes real VRAM on sparse containers. It is still the right call here, because
the whole point of the tier is that it must never refuse.

---

## 2 — Phase 2: the UDC index pool (landed)

`src/compute/streaming/sectorIndexPool.{h,cpp}`, tested device-free in
`tests/suites/test_sector_index_pool.cpp`.

* One slot = one sector = 64 contiguous 32 KiB pages = 2 MiB. `basePageOf(slot)` is
  `slot * 64`, so a decode's 64 destinations are an arithmetic sequence rather than a
  gathered list.
* Bookkeeping only — owns no VRAM, makes no CUDA call. The owner holds the pool base.
* **Three slot states.** `Pending` is not an optimisation, it is the correctness of the
  swap: the instant a slot is reassigned it holds *neither* sector, and a two-state pool
  has to answer a read as one of the two — both wrong, in opposite directions.
* **`planSwap()`** is the O(1) index swap: free list first, then the eviction queue front,
  unbind, bind as `Pending`, emit the job. Everything not named by either queue keeps its
  index. Asserted directly by
  `SectorIndexPoolTest.ASectorNeitherAddedNorEvictedKeepsItsIndex`.
* **`findChunk()` returns three answers**, not two: `Hole` (not resident — draw a coarser
  ancestor, the streamer still owes it), `Absent` (resident, the bake wrote nothing here —
  proved empty), `Page`. Pooling *forces* this to be explicit, because a slot is allocated
  whole while a container is often sparse. `publish()` takes the occupancy mask with no
  default for the same reason: `~0` serves the evicted sector's leftovers as density, `0`
  deletes the world.
* **`collectEvictionCandidates(camera, protect, out)`** — the `protect` predicate is what
  keeps the two queues from fighting. A cell inside its own cascade's window is one the
  addition queue re-proposes the moment it is evicted, and that cycle does not degrade
  slowly: it spends the whole decode budget on one cell with every counter reading healthy.

---

## 3 — Phase 3: the two sort keys (landed)

`src/compute/streaming/sectorStreamKeys.h`. Header-only, `constexpr`, with the four ordering
claims proved by `static_assert` at the bottom of the file.

```
[63..60] LOD field  (4)   [59..32] distance (28)   [31..0] payload (32)
```

Both queues sort **ascending**, so every "descending" field is stored complemented — that is
what lets one radix pass over a flat `uint64` array replace a comparator, and it is why the
payload rides in the low bits (one array to permute, not two).

| | LOD field | distance field | effect |
|---|---|---|---|
| `makeAdditionKey` | `15 - lod` | verbatim | LOD10 → LOD0, near → far |
| `makeEvictionKey` | `lod` | `distMax - d` | LOD0 → LOD10, far → near |

The eviction payload **is a slot index**, which is what makes the swap a pop-and-assign with
nothing to look up in between.

`sectorDistance()` is ring-first-then-exact: Chebyshev shell in the high 11 bits, squared
Euclidean in the low 17. The window is a cube, so shells are what close the horizon evenly;
the fine half orders within a shell. Saturation degrades in the safe direction — the fine
half clamps first (~ring 209) and costs only the within-shell tiebreak; the ring half is
correct out to a 4094-sector window.

> ⚠️ **This reverses a deliberate existing choice.** `sweepDirtyZones()` currently sorts
> *distance before cascade*, with a comment arguing that pure cascade order starves the far
> field while the near field is cold. The new key sorts cascade before distance in the
> **coarse-first** direction, which answers the same concern from the other side — the far
> field is exactly what lands first. That comment must be rewritten, not left to contradict
> the code.

---

## 4 — The Unified Sector Pager: structural outline (proposal)

### 4.1 What it is

One class that owns the whole path from the sector window down to a resident page, replacing
the split between `StreamingManager` (unpacker) and the two pagers' streamed halves
(readers). Roughly: `StreamingManager` absorbs the readers rather than the readers absorbing
each other.

```
UnifiedSectorPager
├── SectorIndexPool        m_udc          slot bookkeeping   (landed)
├── CUdeviceptr            m_udcPool      slots * 2 MiB
├── SectorBitstreamTier    m_bitstreams   fixed slots        (Phase 1, proposed)
├── SectorDecoder          m_decoder      unchanged
├── PacketIoThreadPool     m_io           unchanged
├── LayerSectorStore       m_store        unchanged
├── StagingRing            m_staging      unchanged
└── CUstream               m_stream       one stream, still non-blocking
```

### 4.2 The tick, in five steps

```
update(camera):
  1. place windows        per cascade, cascadeWindowOrigin(camera, lod, dim) — unchanged
  2. build ADDITION queue sweep each window; for every cell not m_udc.claimed(),
                          push makeAdditionKey(lod, sectorDistance(...), cellIndex)
                          sort ascending                              [Phase 3]
  3. build EVICTION queue only if additions.size() > m_udc.freeSlots();
                          collectEvictionCandidates(camera, inWindow, keys)
                          sort ascending                              [Phase 3]
  4. swap                 m_udc.planSwap({additions, cells, evictions, maxDecodesPerTick})
                          -> jobs, each {cell, slot}                  [Phase 2]
  5. service              per job: resolve the container (bitstream tier hit, or an I/O
                          submission that lands in a later tick), decode into
                          basePageOf(slot) + 0..63, and on success
                          m_udc.publish(slot, occupancy)
```

Step 5 is the only asynchronous one, and it is where the existing `m_awaitingDecode` set is
subsumed: a slot bound `Pending` is already `claimed()`, so step 2 will not re-propose it.
That set exists today precisely because `claimSector()` runs at *decode* time, leaving a
window in which a landed-but-undecoded sector reads as a hole and is read a second time
*(quoted: 330 reads submitted for a 270-sector window)*. Pending closes it structurally.

### 4.3 The read side

One entry point replaces both pagers' streamed halves:

```cpp
ChunkResidency lookup(uint32_t lod, int32_t ux, int32_t uy, int32_t uz,
                      uint32_t& outPage) const;
```

Unit → sector cell + slot bit is `floorDiv(u, 4)` and `(u mod 4)` per axis, with the sector's
own layout being x fastest then z then y (matching `SectorSpace::pageAt`). `DensityPager`'s
`makeResidentStreamed` and `CoarsePager`'s `makeResident` both become a call to this plus the
same 32 KiB VRAM→VRAM copy into an arena slot they already do.

**What does NOT merge**, and the asymmetry is load-bearing:

* `DensityPager` keeps its composer (`makeResidentComposed`), its encode path
  (`encodeSectorNow`), its durable-chunk write and its visibility queue. `CoarsePager` has no
  equivalent of any of these — `setBakedCoverage()` is what decides between window and
  composer, and it is LOD0-only by design.
* `CoarsePager` keeps its dormant CSG fill (`fillGroup` / `blendLayersInto`), which is the
  only coarse-cascade CSG the engine has and the only far-field source an unbaked world has.

A "unified pager" that flattened those away would be unifying two things that are already
one (the lookup) at the cost of deleting two that are not.

### 4.4 Order of operations

The dependency that decides the sequence is §0.2 — the composer.

1. **Phase 3** (landed) — no dependencies, no behaviour change until wired.
2. **Phase 2** (landed) — same.
3. Wire 2+3 into `StreamingManager` behind the existing `ToroidalPageCache` interface:
   `lookupPage()` keeps its signature, `find()` becomes `findChunk()`. Blast radius is small
   because both pagers resolve **CPU-side** — nothing on the device reads the cube's
   addressing.
4. **Phase 1.1** — bitstream tier, once §1.1's RAW question is answered.
5. **Phase 1.2** — the reader merge. Cheap once 3 has landed.
6. `VoxelLayerCache` deletion — **last**, and only after the composer has been given another
   source or removed. Not a prerequisite for anything above it.

Steps 1–5 are all reversible and individually testable. Step 6 is neither.

---

## 5 — The dual path, which is §1.1's RAW question answered

§1.1 put the choice plainly: *either RAW gains a device path, or the pager keeps a host
fallback and the tier is not the only source. Pick one explicitly.* This is the pick.

**RAW does not gain a device path.** It cannot cheaply — `SectorDecoder::decodeRaw()` parses
the table of contents on the host and memcpys chunk by chunk, because a RAW container is not
a bitstream and the decode kernel has nothing to rank. So the tier is **not** the only
source, and the two paths are named rather than left implicit:

| | Path A — compressed | Path B — RAW |
|---|---|---|
| decided by | `VoxelLayer::streamsCompressed()` | same predicate, other branch |
| off disk by | `StreamingManager`'s I/O pool | `VoxelLayerCache` on demand |
| VRAM containers | `GpuBitstreamCache` | **none allocated at all** |
| into the cache by | one batched sector decode | `faultInSector`, host path |
| consumed by | the window, then the pagers | `DensityCompositor` |
| window authoritative? | yes | **no** |

### 5.1 The coupling that makes it correct

Three places read the predicate and they have to agree:

1. `StreamingManager::resolveSector()` refuses a RAW layer's sectors, so the sweep marks the
   cell absent and stops proposing it.
2. `VoxelLayerRegistry::anyStreamedCovers()` — **not `anyCovers()`** — is what
   `setBakedCoverage()` is given.
3. `VoxelLayerCache::initialize()` declines to allocate its 64 MiB bitstream cache when the
   store declares RAW.

⚠️ **1 and 2 are one decision, and splitting them is a permanent hole.** A RAW layer the
sweep skips while the window is still called authoritative over it gets no read filed and no
composer run: every chunk of it waits forever for bytes nobody will fetch. That is why the
predicate lives on `VoxelLayer` and not at either call site.

`Inherit` — a store that has not yet seen a container — routes as **compressed**, because
guessing RAW would strip a layer that turns out compressed of its container cache. Asserted
by `LayerStorageTest.TheStorageModeIsWhatRoutesALayerAndInheritRoutesAsCompressed`.

### 5.2 What this does to §0.2

It does not resolve §0.2, it **narrows** it. `VoxelLayerCache` is no longer merely "not on
the streaming path" — it is now path B's cache, with a named owner and a routing rule that
points at it. Step 6 of §4.4 (delete `VoxelLayerCache` last) is therefore not merely
deferred: as long as RAW has no device decode path, that deletion needs the composer given
another source **and** RAW given one, which are two problems rather than one.

---

## 6 — What the pagers turned out to be

§0.1 says the pagers do not unpack anything, and that the reader half genuinely duplicates.
Both are correct. What §0.1 does not say, and what a plan to *delete* the two classes runs
straight into, is what is left once the reader is merged out:

* **`DensityPager`** still owns the LOD0 `DensityArena` and its `CoordinatorResidency`
  policy, `SectorEncoder` and `encodeSectorNow()`, `writeDurableChunk()`, the visibility
  queue, `invalidateChunk()`, mip regeneration, and `makeResidentComposed()` — where a
  `Cleared` page is how an edit gets somewhere to be **written**.
* **`CoarsePager`** still owns the per-cascade `CascadePageOwner`s, the pin/unpin, the fill
  generation, and the dormant CSG fill that is the only coarse-cascade CSG the engine has.

The reader merge deleted the duplication (`findChunk`). The classes are not facades over it,
and deleting them would delete the LOD0 edit path and the unbaked far field with them.

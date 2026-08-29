# 03 — Streaming, residency, caching, eviction

There are **two independent storage hierarchies** in the engine, and conflating them is
the single easiest way to misread the code.

| | hierarchy A — *sectors* | hierarchy B — *packets* |
|---|---|---|
| unit | 4x4x4 = 64 chunks (`kPagesPerSector`) | 4x4x4 = 64 chunks (`kChunksPerPacketEdge`) |
| holds | baked/voxelized layer density | **sculpted / edited** density |
| durable tier | `VoxelLayerFile` (`.voxel` sidecar) | `PacketStore` on disk (`cache/voxelPackets`) |
| warm tier | `BitstreamArena` (host RAM, LRU, size-classed) | `RamStagingCache` |
| VRAM tier | `GpuBitstreamCache` (compressed) + `ToroidalPageCache` (decoded) | `VramPacketManager` |
| driver | `StreamingManager` | `WaterfallStreamerSystem` |
| I/O | `PacketIoThreadPool` via `LayerSectorStore` | `PacketIoThreadPool`, 4 worker threads |

`[confirmed]` — `src/compute/svo/*` vs `src/compute/streaming/*`, wired in
`src/editor/editorVoxelWorld.cpp:850-935` and `SimulationEngine::bringUpStreaming`.

## One driver, and what is still allowed behind it

There is **no streaming feature flag**. The toroidal spatial clipmap is the engine's only
path off disk; `engineConfig.voxelStreaming` is sizing (`pageCubeDim`, `bitstreamCacheMB`,
`ioThreads`) and nothing else. `SectorStreamQueue` — the class that took a blocking file
read on the tick thread — is **deleted**.

What survives is a deliberate asymmetry between the cascades:

| | **coarse cascades (1..10)** | **LOD0** |
|---|---|---|
| source | the toroidal window, exclusively | the window **first** |
| on a miss | `CoarseResidency::Missing` — a hole | depends on *where*, see below |
| CSG fill | **never** — `fillGroup` is dormant code | yes, outside a baked footprint |
| layer blend | **never** — `blendLayersInto` is dormant | yes, via `DensityCompositor` |
| edits | n/a | `decodeInto` / `faultInSector`, always allowed |

`[confirmed]` — `CoarsePager::makeResident`, `DensityPager::makeResident`.

### Why LOD0 keeps a composer and the coarse cascades do not

A bake cannot contain two things: a **live CSG tree**, and an **edit made since the bake**.
Both are LOD0 concerns — you sculpt and place primitives at chunk resolution, not at
cascade 7 — so LOD0 keeps the chain that can produce them and the coarse cascades do not
need one.

The rule that keeps that from undoing the shift is `DensityPager::setBakedCoverage`:

```
window hit                      -> copy 32 KiB, done
window miss, inside a footprint -> Missing. The read is in flight; the window owns
                                   this chunk and a hole is the honest answer.
window miss, outside            -> the composer: durable edit, banked sector,
                                   then CSG + layer blend, then a cleared page.
```

Rebuilding a chunk from CSG on *every* window miss would be correct and would put the
per-frame regeneration cost straight back — measured at a 49 ms camera-move spike before
the shift. Inside a baked footprint the window is authoritative; outside it there is no
window to wait for and the composer is the only source. `[confirmed]` — wired in
`SimulationEngine::bringUpStreaming` to `VoxelLayerRegistry::anyCovers`.

**Measured on `voxelized.scene`, 400 frames:** `1279 window hit / 21402 miss | 1923
answered by the composer instead`. The 1923 are chunks outside the one baked layer's
footprint; the other ~19 500 misses are inside it and correctly report holes that coarser
cascades cover. `Coarse L1: fills 0 ... blends 0` — the coarse CSG path is genuinely
unreached. 0 HOLES in the render list, frame 16.8–17.1 ms.

⚠️ **The consequence, stated plainly:** an **unbaked** world now has no far field. Every
coarse group returns `Missing` because nothing has written a `.voxel` for the window to
read. LOD0 still draws from CSG. Baking is no longer an optimisation, it is how the coarse
cascades get content at all.

## The density read path — spatial

`makeResident` does not fetch anything. It reads a window somebody else filled.

```mermaid
graph TD
    REQ["DensityPager::makeResident(cx,cy,cz)"]
    RES{"arena already holds it?"}
    LOOK["ToroidalPageCache::find(0, cx,cy,cz)<br/>slot = cell mod dim, compare occupant"]
    ACQ["DensityArena.acquire → slot"]
    COPY["cuMemcpyDtoDAsync, 32 KiB VRAM→VRAM"]
    PAGE["32 KiB page in UnifiedPagePool"]
    HOLE["ResidencyStatus::Missing<br/>no page taken, no work scheduled"]

    REQ --> RES
    RES -->|yes| PAGE
    RES -->|no| LOOK
    LOOK -->|miss| HOLE
    LOOK -->|hit| ACQ --> COPY --> PAGE
```

Four things are **absent** from that graph and their absence is the whole change: no file
read, no `TieredBitstreamStore` walk, no `CsgEvaluator`, and no
`generate_brick_mip_kernel`. The bake writes all eleven cascades, so the pyramid over a
chunk arrives from disk as coarse pages rather than being rebuilt from the fine one on
every fault — two launches per chunk, deleted.

**A miss takes no arena slot.** Acquiring one for a chunk with no bytes behind it would
evict something that *is* resident in order to hold air. `[confirmed]` —
`DensityPager::makeResidentStreamed`, `src/compute/svo/densityPager.cpp`.

`CoarsePager::makeResidentStreamed` is the same shape one cascade up, with the group
anchor divided by `coarseGroupSpan(lod)` to get the coordinate that cascade's window is
addressed by. Mixing the two — reading cascade 7's window at cascade 0's scale — lands
128 groups away from the truth.

## The density read path — authoring

```mermaid
graph TD
    REQ["DensityPager::makeResident(cx,cy,cz)"]
    ARENA["DensityArena.acquire → slot<br/>(CoordinatorResidency chooses / evicts)"]
    T1["TieredBitstreamStore::get(macroIdx)"]
    WARM["BitstreamArena (L2 warm, host RAM)"]
    DUR["durable tier<br/>WaterfallBitstreamStore → RAM cache → disk"]
    SEC["SectorBitstreamStore::getSector<br/>(whole 64-page sector, masked decode)"]
    REGEN["VoxelGenerationSource::generate<br/>CSG + layer blend, on the GPU"]
    PAGE["32 KiB page in UnifiedPagePool"]
    MIP["generate_brick_mip_kernel 32→16→8"]

    REQ --> ARENA --> T1
    T1 --> WARM
    T1 --> DUR
    T1 -->|hit| PAGE
    T1 -->|miss| SEC
    SEC -->|hit| PAGE
    SEC -->|miss| REGEN --> PAGE
    PAGE --> MIP
```

`[confirmed]` — `src/compute/svo/densityPager.cpp`,
`src/compute/svo/tieredBitstreamStore.h`.

The order matters and is the authoring residency contract: **decoded bytes beat
regeneration**, and regeneration only happens when a `Regenerator` is installed
(`allowsDiscard()`). This path is still what a live CSG tree with no bake uses — it has no
window to read, because nothing has been written to disk for a window to cover.

## The page pool and its ledger

**One pool, one ledger, no reservations.**

- `memory::UnifiedPagePool` — a FIFO ring of 32 KiB pages tagged with an owner cascade
  (`kNoOwner = 0xFF`). `acquire(cascade)` / `release(pageIndex)`. It has no idea what a
  chunk is. `[confirmed]` — `src/compute/memory/unifiedPagePool.h`.
- `svo::CascadeBudgetCoordinator` — the ledger: `PageKey -> pageIndex`, visibility
  frames, resident-children counts, per-cascade stats.
- `svo::GlobalPageManager` — the front door. `planResidency(needed, budget, ops)`,
  `pin` / `unpin`, `mayEvict` veto chain, one `CascadePageOwner` per cascade.

Because the pool is FIFO, **the arena cannot infer an eviction from the slot it was
handed** — the ledger must tell its mirror explicitly. That is what
`CascadePageOwner::onPageRevoked` / `CoordinatorResidency::onUnbound` exist for.
`[confirmed]` — `src/compute/svo/coordinatorResidency.h:45-67`.

### Eviction policy

**Capacity is the only eviction.** Distance rings are gone: nothing is demoted because
the camera moved. Two mechanisms remain:

1. **Density pages** — `CascadeBudgetCoordinator` matches an addition queue against an
   eviction queue. Eviction order is **coarse last**: `sortEvictionQueue` orders by
   ascending LOD, then by `lastVisibleFrame`. A page with resident children is never a
   candidate. `[confirmed]` — `src/compute/svo/virtualGeometryFrame.cpp:74-113`.
2. **Mesh vertices** — `VoxelRenderManager::enforceGeometryBudget` runs every tick with
   a ceiling of 85% of the pool's vertex capacity and nothing else as input.
   `[confirmed]` — `src/compute/svo/voxelRenderManager.cpp:476-504`.

Addition order is the mirror image: `sortAdditionQueue` sorts **descending LOD first,
always** — the coarse-to-fine order is what keeps an ancestor ahead of its children, and
no priority may reorder across cascades. Within a cascade, the vista's `guaranteed` flag
wins, then distance. `[confirmed]` — `src/compute/svo/virtualGeometryFrame.cpp:55-72`.

This is governing rule 7: **coarse-first allocation, fine-first eviction**. Under
pressure the world goes blurry, never holey.

### Guarantee propagation

`expandNeededAncestors` walks each needed key up to `maxLod`, and a `guaranteed` flag
propagates **upward**: an ancestor of a guaranteed chunk is what the puller reads while
the chunk itself is still baking, so demoting it would make the guarantee depend on the
very arrival it covers for. `[confirmed]` — `src/compute/svo/virtualGeometryFrame.cpp:17-52`.

## Sector streaming, spatial (hierarchy A)

### The toroidal model

Eleven nested 3D ring buffers, one per cascade, each centred on the camera.

```
cascade 0    8^3 chunks around the camera        chunk pitch  1x
cascade 1    8^3 groups   ...                                 2x
   ...
cascade 10   8^3 groups   ...                              1024x
```

A cell's slot is `cell mod dim` on each axis — three modulos and one compare, no hash, no
LRU list, no reference count. Moving the camera moves an **origin**; every slot stays
exactly where it was, and the ones now outside the window become the dirty zone. Filling
the dirty zone is the entirety of streaming.

```mermaid
graph LR
    CAM["setCameraChunk(cx,cy,cz)"] --> SHIFT["shiftWindows()<br/>origin per cascade = cam >> lod - dim/2"]
    SHIFT --> DROP["slots holding an out-of-window cell are unbound"]
    DROP --> DIRTY["forEachDirtySector → work list"]
    DIRTY --> VRAM{"bitstream cube holds it?"}
    VRAM -->|yes| DEC["decode from VRAM, no disk"]
    VRAM -->|no| RESOLVE{"any layer baked it?"}
    RESOLVE -->|no| ABSENT["markSectorAbsent — an ANSWER, asked once"]
    RESOLVE -->|yes| IO["PacketIoThreadPool::submitRead"]
    IO --> COMP["drainCompletions → pinned staging → bindSector → decode"]
    COMP --> DEC
    DEC --> CUBE["ToroidalPageCache: 64 pages bound"]
```

`[confirmed]` — `src/compute/streaming/toroidalTable.h`,
`src/compute/streaming/streamingManager.cpp`.

Three properties follow structurally, not by convention:

- **A stale hit is unconstructible.** `cell mod dim` is total — every cell in the world
  maps to *some* slot, including cells the window has never covered — so the slot index
  alone cannot say what is in it. Each slot records its occupant's cell key; a shift drops
  every slot whose occupant now fails `covers()`. Tested:
  `ToroidalTableTest.ACellOutsideTheWindowIsNeverFoundEvenThoughItHasASlot`.
- **The dirty zone is enumerated from the table, not remembered from the shift.** A fill
  that failed last tick is naturally retried this one, and a diagonal camera step cannot
  be got wrong by three independent slab computations.
- **A sector the bake never wrote is an *answer*.** `markSectorAbsent` claims the sector
  cell with no pages behind it, so the sweep stops proposing it. Without that, an absent
  sector is re-read every tick for as long as the window covers it — the shape the old
  queue's `absent` counter existed to make visible.

### What replaced the inline demand read

`SectorStreamQueue::requestDemand` took its read **inline, on the tick thread**, because
the caller was a `CoarsePager` fill about to stamp a page of air over density sitting on
disk. That was correct and unbudgetable: a file read in the middle of a geometry frame,
capped only by `maxDemandReadsPerTick = 64` as a ceiling on the burst. **The class is
deleted**; this section records what took its place.

The reason for it went before the read did. A fill can no longer stamp air over pending
bytes because **a fill is no longer what discovers a miss** — the window is filled ahead of
the pager, and a pager that finds nothing reports `Missing` and takes no page. So:

| gone | replaced by |
|---|---|
| `requestDemand` inline read | `PacketIoThreadPool::submitRead`, on I/O threads |
| `beginTick(demandReadBudget)` | `maxReadsInFlight` — a latency ceiling, not a stall ceiling |
| demand-vs-prefetch queues | one dirty sweep, sorted nearest-first then finest |
| `announceLanded` → `invalidateGroupFill` | nothing: a landing binds the cube, and the next `makeResident` reads it |
| `sectorWaits[lod]` / `outWaiting` | `StreamingManagerStats::dirtySectors`, `readsInFlight` |
| ticket coalescing map | the I/O pool's own `isInFlight` dedup, on a stable per-sector id |

⚠️ **One inline read survives, on a dormant path.**
`CoarsePager::blendLayersInto` still calls `VoxelLayer::ensureSectorResident`, which seeks
a shared `FILE*` on the calling thread. Nothing reaches it — `makeResident` is a lookup and
a copy — but it is the line anything reviving coarse CSG fill has to answer for, and
`SectorStreamQueue`, which used to budget and prioritise exactly that read, no longer
exists to be reached for. `[confirmed]` — grep `ensureSectorResident`.

### Disk I/O

`StreamingManager::LayerSectorStore` is an `IPacketStore` over the `.voxel` sidecars, so
`PacketIoThreadPool` can drive them unchanged. Two details are load-bearing:

- ⚠️ **The pool must be put in `BlobFormat::Raw`.** Its default validates every read as a
  `PacketBlobHeader` and drops anything else — a sector container carries its own header,
  so the default rejects all of them as `BadMagic`, which in the log is indistinguishable
  from a corrupt file. Observed: 91 reads submitted, 91 failed, a world that ran stably and
  drew nothing. See [09](09-risks-and-debt.md) C8.
- **It does not call `VoxelLayerFile::readSector`.** That seeks one shared `FILE*` and
  would serialise every worker. It asks `VoxelLayerFile::locate` where the bytes are —
  pure, and safe to ask concurrently because the index is immutable between `open()` and
  `close()` — and reads them through a handle of its own, checked out per worker.
- **The packet index is a stable, never-recycled id per `(layer, cascade, sector)`.** The
  pool dedups in-flight reads by that id, which is what turns sixty-four groups wanting one
  sector into one read; a recycled id would let one sector's completion be filed as
  another's.

### VRAM caches on this path

`ToroidalPageCache` holds **decoded** pages: `cascades * dim^3` slots of 32 KiB, default
11 x 8^3 = 176 MiB. Addressed by chunk coordinate. There is no fault path in it at all — a
miss is a miss, and filling the cell before the pager asks is `StreamingManager`'s job.
The dimension is rounded down to a multiple of `kSectorEdge`, because a decode writes a
whole sector and its 64 destinations must be an **aligned** 4^3 block of the torus;
anything else scatters half a sector across the wrap. `[confirmed]` —
`src/compute/svo/voxelLayerCache.h`, tested by
`ToroidalPageCacheTest.ADimensionThatIsNotAWholeNumberOfSectorsIsRoundedDown`.

`GpuBitstreamCache` holds **compressed** containers, and is now addressed **two ways over
one pool**:

- *by key* — `find` / `upload` / `invalidate`, what `SectorDecoder` uses. A flat hash, no
  geography. This is the path a re-bake or an edit invalidates through.
- *spatially* — `findSector` / `bindSector`, eleven toroidal **sector** cubes. Three
  modulos and a compare.

Storage is still the byte ring: liveness is `m_written - record.writtenAt > capacity`,
with tombstones and cross-stream `lastRead` fencing exactly as before. What is new is that
**retirement takes the spatial binding down with the bytes**, guarded by a `writtenAt`
compare — the ring reclaims by position and nothing else, so an indirection entry left
pointing into reclaimed bytes would decode whatever landed there next. Tested:
`SpatialBitstreamTest.TheCursorLappingASectorTakesItsSpatialBindingWithIt`.

### Double-buffered indirection, and why

Containers are variable-length (a sparse sector encodes to a few KiB, a full one to
~745 KiB), so the ring fragments: the write cursor laps regions that are **still inside the
window**, dropping live sectors in order to reclaim dead bytes between them.

Compaction evacuates those regions ahead of the cursor, on the streaming stream. It cannot
edit the table `SectorDecoder` and the pagers are reading, so:

```mermaid
sequenceDiagram
    participant SM as StreamingManager::update
    participant C as GpuBitstreamCache
    participant S as streaming stream
    participant R as readers (pagers, decoder)

    SM->>C: beginCompaction(stream)
    C->>C: back := copy of front
    C->>S: cuMemcpyDtoDAsync per rescued entry
    C->>C: new offsets written to BACK only
    C->>S: cuEventRecord(done)
    R->>C: findSector → FRONT, old offsets, still valid
    SM->>C: pollCompaction — cuEventQuery, never a wait
    C->>C: m_front ^= 1
    R->>C: findSector → new offsets
```

The safety argument is arithmetic, not a lock. An entry is **worth** evacuating once the
cursor is within two budgets of lapping it, and **safe** to evacuate while it is more than
one budget away — and a pass allocates at most one budget. So candidates come from the band
`(capacity - 2*budget, capacity - budget]`, and the source regions provably survive to the
flip. Ordinary uploads during a pass eat that margin; when it is gone the pass is
**abandoned** (`compactionsAborted`), which is free because the front was never touched.
`[confirmed]` — `GpuBitstreamCache::beginCompaction`, tested by
`SpatialBitstreamTest.CompactionRelocatesAnAgeingEntryAndTheFlipIsWhatPublishesIt`, which
asserts the front still answers with the *old* address between `begin` and the flip.

### Threading and stream isolation

- `StreamingManager::update()` and every read of every table run on the **tick thread**.
  The tables are not shared with the I/O threads.
- The I/O pool owns its completion queue and touches only `VoxelLayerFile`'s immutable
  index and its own `FILE*` handles.
- The streaming stream is created `CU_STREAM_NON_BLOCKING`, so a decode queued on it does
  not serialise against the frame. Being non-blocking also puts it in **neither half of the
  frame handshake**, which is exactly the shape of [09](09-risks-and-debt.md) C1 — so the
  ordering is explicit and is taken on every stream that reads a page out of the cube:
  `tickStreaming` fences into main and async right after `update()`, and
  `extractForCamera` calls `SimulationEngine::fenceStreamingInto(geometry->stream())`
  alongside its `waitOnSyncFence` block. Each is one `cuEventRecord` plus one
  `cuStreamWaitEvent`. Without it, Phase 3's `cuMemcpyDtoDAsync` reads the clear the decode
  issued and the chunk meshes as air — intermittently, and never under a debugger.
  `[confirmed]` — `src/editor/editorVoxelWorld.cpp`, `SimulationEngine::tickStreaming`.
- **Nothing on the tick thread ever waits.** `pollCompaction` is `cuEventQuery`; the pinned
  staging ring **refuses** a claim it cannot satisfy without waiting and holds the
  completion over to the next tick (`stagingDeferrals`). Host `cuStreamSynchronize` appears
  exactly once, in `destroy()`.

## The per-layer unpack cache (`VoxelLayerCache`)

⚠️ **Not superseded, and deliberately kept.** `ToroidalPageCache` replaced it as the source
`makeResident` reads, but `DensityCompositor::blendLayer` still acquires a *specific
layer's* decoded page through it in order to composite — and that composite is the LOD0
path preserved above. Its round-robin over a `DensityArena` (`kPagesPerSector * 32` slots =
32 sectors = 64 MiB) therefore stays.

The sizing note remains the measured one: at one sector's worth of slots each fault filled
the cache exactly and evicted the whole previous fault — 64 pages decoded, ~1 used,
22.6 ms/frame. 32 sectors is the knee. `[confirmed]` — `src/compute/svo/voxelLayerCache.h`.

`DensityArena` is likewise untouched. It governs residency in `UnifiedPagePool` — the
working set the *mesher* reads — which the toroidal cube does not replace: the cube is the
**source**, the pool is the **destination**, and pages still leave the pool under capacity
pressure the way they always did.

## Packet streaming (hierarchy B — the waterfall)

`WaterfallStreamerSystem` is a three-tier residency machine over a fixed radius model:

```
disk (PacketStore)  --read-->  RAM (RamStagingCache)  --upload-->  VRAM (VramPacketManager)
                    <--write--                        <--download--
```

- `vramRadius` = `streamingRadius` (default 512 m), `ramRadius` = 2.5x that.
- Budgets per tick: 64 RAM requests, 4 uploads, 4 demotions, 16 releases.
- I/O is genuinely asynchronous: `PacketIoThreadPool` runs 4 workers with a ticket queue,
  cancellation, and `drainCompletions` on the tick thread.

`[confirmed]` — `src/compute/streaming/waterfallStreamer.h:12-40`,
`src/editor/editorVoxelWorld.cpp:876-905`.

`WaterfallBitstreamStore` splices individual chunk bitstreams into and out of 64-chunk
packets so it can present an `IBitstreamStore` (per-`macroIdx`) face over a packet store.
`[confirmed]` — `src/compute/streaming/waterfallBitstreamStore.cpp`.

If any part of the bring-up fails (no writable cache directory, workers won't start,
VRAM ring won't allocate) the whole hierarchy is simply off and sculpted density stays in
unbounded host RAM for the session, with a warning. `[confirmed]` —
`src/editor/editorVoxelWorld.cpp:866-925`.

## The radial pull: VoxelStreamer — **dormant**

⚠️ `VoxelStreamer::update` is **not called from the frame path**. `extractForCamera` drives
`SimulationEngine::tickStreaming` and nothing else. The class is kept, and its
ticket-queue half is gone with `SectorStreamQueue`: it has no way to ask for a sector off
disk any more, by design.

Two reasons it was not deleted: `fenceAgainst` is still live on the edit path, and
`VoxelStreamerTest` covers the priming ramp and the desired-set arithmetic, which is the
shape any future push-side prefetch would reuse. `[confirmed]` —
`src/compute/svo/voxelStreamer.h`.

What it does when driven, for the record. It:

1. Rebuilds a radial desired set when the camera crosses a chunk boundary, with a
   **priming ramp** (`primingStartRadius` 96 m, `primingGrowthPerTick` 64 m) so the first
   frames do not ask for everything at once.
3. Faults pages in and stamps CSG placements — **on its own CUDA stream**. See
   [05](05-execution-and-sync.md); this is the largest open synchronisation question in
   the engine.

## Reading the health counters

| counter | healthy | what a bad value means |
|---|---|---|
| arena `slotsInUse` | at capacity | a full arena is normal, not a leak |
| `allocFail` | flat | cumulative, and belongs to the **mesh pool**, not the arena |
| `HOLES` | 0 | not capacity-bound: 384→1024 MiB cut allocFail 70% and left holes flat |
| `sectorChunks / sectorEncodes` | 64 | 1.0 means per-chunk banking, the batch is not working |
| `CsgEvaluator::truncated` | 0 | leaf budget too small; far field is approximate |
| `brokenMipChains()` | 0 | a gap in the ancestor chain is a hole no cascade will fill |
| `residencyRequests / residencyAcquires` | high ratio | the per-frame `m_densityFilled` set is collapsing duplicates as intended |

`[confirmed]` — the counters and their interpretations are in the heartbeat logging at
`src/editor/editorVoxelWorld.cpp:1290-1470`.

### Spatial path counters

| counter | healthy | what a bad value means |
|---|---|---|
| `DensityPagerStats::composerFallbacks` | small, and only outside baked footprints | tracking the window's miss count inside a baked scene means `setBakedCoverage` is not answering and the per-frame CSG cost is back |
| `CoarsePagerStats::fills` / `subdivided` / `layerBlends` | **0** | the coarse CSG path is dormant; a non-zero value means something revived it |
| `streamHits` / (`streamHits + streamMisses`) | rises and settles high | a settled camera still missing means the sweep is not keeping up |
| `StreamingManagerStats::dirtySectors` | → 0 when the camera stops | a floor above zero is sectors that resolve to nothing but are not being marked absent |
| `completionsStale` | small, ∝ camera speed | large means read latency exceeds the time the window stays put — raise `pageCubeDim` |
| `stagingDeferrals` | 0 | the pinned ring is too small for the completion rate; it defers, it never stalls |
| `sectorsAbsent` climbing forever | — | the sector cube is being cleared under the sweep |
| `decodesFromVram` | non-zero once the camera turns back | 0 means the bitstream ring is too small to outlive the page cube |
| `GpuBitstreamCacheStats::compactionsAborted` | occasional | a run of them means `compactionBudgetBytes` is small against the upload rate |
| `tableFlips` | tracks `compactions` | a gap means passes are being abandoned, not landing |

**Observed once**, on `voxelized.scene` at 400 frames with a moving camera: 91 submitted /
91 completed / 0 failed / 77 absent, 82 decoded from disk, 0 from VRAM, 0 refused, 9 stale,
0 staging deferrals, LOD0 cube holding 512 of 512 pages. `DensityPagerStats::decodes` and
`regenerations` both 0, which is the assertion that nothing reached the fault path.

⚠️ The healthy column is otherwise derived from the design, not from a sweep — one run on
one scene has not exercised a window that cannot keep up, a compaction pass, or a camera
that turns back onto its own trail.

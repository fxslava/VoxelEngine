# 03 — Streaming, residency, caching, eviction

There are **two independent storage hierarchies** in the engine, and conflating them is
the single easiest way to misread the code.

| | hierarchy A — *sectors* | hierarchy B — *packets* |
|---|---|---|
| unit | 4x4x4 = 64 chunks (`kPagesPerSector`) | 4x4x4 = 64 chunks (`kChunksPerPacketEdge`) |
| holds | baked/voxelized layer density | **sculpted / edited** density |
| durable tier | `VoxelLayerFile` (`.voxel` sidecar) | `PacketStore` on disk (`cache/voxelPackets`) |
| warm tier | `BitstreamArena` (host RAM, LRU, size-classed) | `RamStagingCache` |
| VRAM tier | `GpuBitstreamCache` (compressed) + `VoxelLayerCache` (decoded) | `VramPacketManager` |
| driver | `SectorStreamQueue` + `VoxelStreamer` | `WaterfallStreamerSystem` |
| I/O | **inline on the tick thread** | `PacketIoThreadPool`, 4 worker threads |

`[confirmed]` — `src/compute/svo/*` vs `src/compute/streaming/*`, wired in
`src/editor/editorVoxelWorld.cpp:850-935`.

They meet at exactly one point: `WaterfallBitstreamStore` implements
`svo::IBitstreamStore` and is installed as the **durable tier** of the
`TieredBitstreamStore` the `DensityPager` reads. `[confirmed]` —
`src/editor/editorVoxelWorld.cpp:914-923`, `SimulationEngine::setDensityBitstreamStore`.

## The density read path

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

`[confirmed]` — `src/compute/svo/densityPager.cpp:159-390`,
`src/compute/svo/tieredBitstreamStore.h`.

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

## Sector streaming (hierarchy A)

`SectorStreamQueue` is **the one path off disk for a layer sector**. It replaced a
radius: distance is now one *contributor of low-priority tickets*, not the gate on the
tier. `[confirmed]` — `src/compute/svo/sectorStreamQueue.h:70-80`.

```mermaid
stateDiagram-v2
    [*] --> Absent: bake wrote nothing here
    [*] --> Queued_Prefetch: VoxelStreamer radial sweep
    [*] --> Served_Inline: requestDemand within tick allowance
    Queued_Prefetch --> Queued_Demand: promoted by render path
    Queued_Demand --> Served: service(maxReads)
    Queued_Prefetch --> Served: service(maxReads)
    Served_Inline --> [*]
    Served --> [*]: announceLanded → CoarsePager::invalidateGroupFill
```

Two rules are structural:

- **A demand read is taken inline**, inside `requestDemand`, because the caller is a fill
  that would otherwise stamp a page of air over density sitting on disk — and a page
  stamped as a completed fill is one the mesher measures as empty and never asks about
  again. `beginTick(demandReadBudget)` caps the burst; past it, `requestDemand` queues
  and returns `false`, and the caller **must not treat absence as emptiness**.
  `[confirmed]` — `src/compute/svo/sectorStreamQueue.h:82-100`,
  `CoarsePager::blendLayersInto(..., bool& outWaiting)`.
- **A sector that exists in neither L2 nor the file is never queued.** Otherwise it would
  be re-asked forever and each refusal would read as an I/O failure.
  `[confirmed]` — `VoxelLayer::sectorAvailable`, `src/compute/svo/voxelLayer.h:180-186`.

When a sector lands, `announceLanded` marks every coarse page over it as needing a
refill. Without that, a page keeps the air it was filled with while the bytes were still
on disk, and nothing ever asks again. `[confirmed]`

### VRAM caches on this path

`VoxelLayerCache` (one per layer) holds **decoded** pages: a round-robin `DensityArena`
of `kPagesPerSector * 32` slots = 32 sectors = 64 MiB. The sizing note is explicit and
measured: at one sector's worth of slots, each fault filled the cache exactly and evicted
the whole previous fault — 64 pages decoded, ~1 used, 22.6 ms/frame. 32 sectors is the
measured knee. `[confirmed]` — `src/compute/svo/voxelLayerCache.h:17-42`.

`GpuBitstreamCache` holds **compressed** containers in VRAM as a byte ring (default
64–128 MiB). Liveness is `m_written - record.writtenAt > capacity` — no LRU bookkeeping
at all. Two subtleties:

- A re-uploaded or invalidated key leaves a **tombstone** in the order deque. It still
  owns ring bytes and still remembers which stream last read them, which is exactly what
  the overwrite must fence against. `[confirmed]` — `src/compute/svo/gpuBitstreamCache.cpp:66-95`.
- Retirement fences cross-stream: if the retiring region's `lastRead` stream is not the
  writer, it records an event on the reader and makes the writer wait.
  `[confirmed]` — same range, `m_stats.crossStreamFences`.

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

## The radial pull: VoxelStreamer

`VoxelStreamer::update(cameraWorldPos)` is called first in `extractForCamera`. It:

1. **Always** services the ticket queue — `beginTick(maxDemandReadsPerTick=64)` then
   `service(maxSectorReadsPerTick=8)`. This runs *before and independently of*
   `m_config.enabled`, because that flag turns the radial *prefetch* off and used to
   return early, which stopped every read off disk including the ones the render path was
   blocked on. `[confirmed]` — `src/compute/svo/voxelStreamer.cpp:126-145`.
2. Rebuilds a radial desired set when the camera crosses a chunk boundary, with a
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
| `sectorWaits[lod]` climbing without `layerBlends` | — | a stream queue nobody is servicing |
| `CsgEvaluator::truncated` | 0 | leaf budget too small; far field is approximate |
| `brokenMipChains()` | 0 | a gap in the ancestor chain is a hole no cascade will fill |
| `residencyRequests / residencyAcquires` | high ratio | the per-frame `m_densityFilled` set is collapsing duplicates as intended |

`[confirmed]` — the counters and their interpretations are in the heartbeat logging at
`src/editor/editorVoxelWorld.cpp:1290-1470`.

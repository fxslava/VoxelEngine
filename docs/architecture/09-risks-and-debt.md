# 09 — Architectural risks, technical debt, performance

## 0.8.3 development integration

The following six issues remain open after approval. The [measured evidence](../w83-results.md) belongs to the experimental checkpoint. A release smoke check cannot close them.

| Risk | Evidence and next validation |
|---|---|
| Intermittent GPU hangs | DXGI 0x887A0006 on control CaveClay during Undo and combined Boundary before the first live stroke. Both passed on retry. Collect crash breadcrumbs and correlate the private sampler with compute and graphics fences. Cause unknown. |
| MountainCaves coverage | Both CaveFlight runs lost same-view coverage on 13 frames. Compare raster IDs across return and refinement with the retired cut and feedback age. |
| Cold authoring latency | First materialization and scripted edits can stall for seconds. Separate file reads, journal setup, composition and first GPU publication. |
| Constrained residency | 128 and 256 MiB pressure can force coarser cuts, churn and delayed off-focus refresh. Track protected victims, revisions and repeated eviction under continuous editing. |
| Integrated hard shadows | Receiver-plane PCF correction remains enabled. Small contacts can still disappear. Recheck receiver bias, contact coverage and leaks at fixed light and camera poses. |
| RTX 5070 and CUDA | Run the native discrete profile and CUDA build, runtime, seam, residency, lighting and editing comparisons on the primary development machine. Equivalence is unverified. |

## 0.7.1.1 spline stability checkpoint

**Open DX12 driver timeout.** During spline editing at `ffd038c`, Windows recorded LiveKernelEvent 141 and the editor reported DXGI_ERROR_DEVICE_HUNG (0x887A0006). DRED did not identify a faulting command or address. The subsequent timestamp readback crash, Jolt broadphase exhaustion and sampler queue allocation failures were separate findings. The initiating GPU timeout remains unexplained. Controlled device removal only tests shutdown.

Use DiagnoseSplineGalleryDX12.cmd for further reproduction. Preserve the DX12 session and error logs, matching symbols and dumps. Correlate any future DRED fault or incomplete list with the recorded density batches and graphics frame slots before assigning a cause. See [the investigation](../wave711-diagnostics.md).

## 0.7.1 modeling and terrain contact

F6 now follows live CSG and editable baked journals. Legacy frozen entity and raw heightmap scenes remain unsupported by contact. Collision capture serializes access to mutable sampling scratch within each snapshot. Fast continuous modeling can still pause movement behind guarded pages. A large bake waits on the private worker. Exact regional bakes exclude global masks and may reject overlapping predecessor boxes conservatively.

The focused integration routes cover a moving procedural blocker, a live tunnel, baking in flight and a wall sweep after a cross-backend reload. Broader physical seam, sculpt, Play and renderer items from 0.7.0 remain open. The isolated DX12 device removal during earlier modeling evaluation has no confirmed cause.

## Wave 7 development checkpoint (0.7.0)

The MountainCaves evaluation covers specific routes on CUDA and DX12. The following work remains open.

- Qualify mixed-LOD physical seams with bidirectional capsule and sphere crossings during page replacement.
- Verify live sculpting collider updates, including added rock, removed support, stale jobs and sleeping bodies.
- Integrate terrain contacts into general Play mode. Active CUDA Play bodies currently contribute demand while the capsule and test sphere use a dedicated collision world.
- Measure CUDA return-flight refinement latency independently of collision residency. See the observations below.

## Wave 7 renderer observations

- After a flight long enough to evict fine levels, CUDA reportedly took tens of seconds to refine on return. Previous detail appeared to linger. DX12 recovered smoothly at approximately 150–300 m/s. CUDA correctly reopened the edited mountain cave scene. These are manual observations. Trace the same returning keys from feedback through admission, bake, publication and first rendered detail on both backends. Record queue priorities, stale feedback, free slots, eligible victims, evictions and handoff before assigning a cause.
- A separate combined ridge-sculpt run recorded 11 frames of viewport-wide L4 with no physical evictions. Keep this finding separate from the return-flight delay.
- Render seam continuity still needs verification. Physical seam failures belong to the collision workstream. Lagrangian erosion and unrelated CUDA latency tuning remain deferred.

Ordered by severity within each class. Every entry says what was read, what follows from
it, and what is *not* established.

⚠️ **The toroidal spatial clipmap is the only streaming path.** The feature flag is gone
and `SectorStreamQueue` is deleted — see [03](03-streaming-and-residency.md). Entries in
section **R** are closed by that change and are kept for their measurements; entries in
section **D** name what was deliberately *not* deleted and why.

---

## C — Correctness and concurrency

### C1. The `VoxelStreamer` stream is in neither half of the CUDA/DX12 handshake

**[confirmed]** — `VoxelStreamer` owns a private lowest-priority stream
(`voxelStreamer.cpp:47`) on which it:

- faults density pages in (`makeResident(..., m_stream, NonBlocking)`, `:469`),
- stamps CSG placements into those pages (`stampPlacementsInto(..., m_stream)`, `:434, :528`),
- flushes the page table to the GPU (`flushTableToGPU(m_stream)`, `:429, :674`).

`extractForCamera` takes `waitOnSyncFence(waitValue, ...)` on **main, extract and
geometry** — never on the streamer stream (`editorVoxelWorld.cpp:1225-1234`). Nothing
records an event on the streamer stream before the frame's `simSignal` either. Its only
ordering primitive, `fenceAgainst()`, has exactly one caller:
`SimulationEngine::orderEditAfterStreaming` (`simulationEngine.cpp:626`), which runs on
the *editor edit commands*, not on the frame path. Exhaustive grep.

**What follows [inference]:** density page contents and page-table entries written on the
streamer stream are read by the mesher on the geometry stream with no CUDA-level ordering
between them. The CPU-side page table says "resident" the moment `setPageIndexForChunk`
returns, which is what Phase 3 and Phase 4 consult — but the *bytes* may still be in
flight. Symptom would be intermittent wrong geometry (air where rock is, or a stale
neighbour at a chunk face) that does not reproduce under a debugger.

**What is not established [unknown]:** whether this is observable in practice.
`present()`'s per-frame full queue flush and the streamer's lowest-priority scheduling may
be hiding it. It is also possible that under the current default configuration the
streamer's fault-in path rarely runs concurrently with a mesh wave.

**Note:** `VoxelStreamer` also quarantines retired page indices for
`pageReuseDelayTicks = 4` ticks. That is a heuristic delay, not a fence, and it is the
only thing standing between a retired page and a mesh wave still reading it.

**This specific hazard is closed, and a new one was closed with it.**
`VoxelStreamer::update` is not called from the frame path at all any more — `extractForCamera`
drives `SimulationEngine::tickStreaming` and nothing else — so nothing faults pages or
stamps placements on the streamer stream during a frame. `StreamingManager` has its own
stream and it is
`CU_STREAM_NON_BLOCKING`, which puts it in neither half of the handshake by exactly the
same construction, so the ordering is taken explicitly on **every** stream that reads a
page out of the cube:

- `SimulationEngine::tickStreaming` fences into main and async immediately after
  `update()`;
- `extractForCamera` calls `SimulationEngine::fenceStreamingInto(geometry->stream())`
  alongside its `waitOnSyncFence` block, because the geometry stream belongs to
  `VirtualGeometryManager` and the engine cannot reach it.

Each is one `cuEventRecord` plus one `cuStreamWaitEvent`, no host wait. Without them,
Phase 3's `cuMemcpyDtoDAsync` out of the cube reads the clear the decode issued and the
chunk meshes as air — the same intermittent, debugger-proof symptom described above.
`[confirmed]` — `StreamingManager::fenceInto`, `src/editor/editorVoxelWorld.cpp`.

**Not established [unknown]:** whether three fence points are the complete set. Any future
consumer that reads `ToroidalPageCache::poolBase()` on a fourth stream must take one too,
and nothing in the type system enforces that.

### C2. `writeDurableChunk` / `encodeSectorNow` have no production callers

**[confirmed]** — grep across `src/` finds callers only in `tests/`. Consequences:

- The `TieredBitstreamStore` durable tier — and therefore the entire packet waterfall
  hierarchy as a *density* store — is **wired but never written** at runtime. It is
  installed (`editorVoxelWorld.cpp:914-923`) and its residency machine and I/O threads
  run, but nothing puts density into it.
- Runtime sculpting survives eviction only because an edit *is* a CSG node
  (`RockModifierSystem::Placement`), so regeneration reproduces it. Any edit that is not
  representable in the CSG tree would be lost on eviction. **[inference]**

**[hypothesis]** This is the not-yet-landed half of the roadmap's "two injectors": the
`AutonomousBrushManager` that would own this path exists as a header
(`src/compute/svo/autonomousBrushManager.h`, 7.5 KB) with **no `.cpp` and no users**.
Confirmed dead by grep.

### C3. `core::Engine` is a second composition root that never runs the geometry pipeline

**[confirmed]** — `VoxelRenderManager::updateGeometryCache()` has one caller and it is in
the editor. `core::Engine::run` calls `simEngine.update()` (particle graphs +
`extractRenderData`) and its own inline fence arithmetic, but never `m_geometry.update()`.

**Risk:** two frame loops with different fence schedules, only one of which is
`FrameSyncTest`-covered. `core::Engine` computes `waitDX12/signalCUDA/signalDX12` by hand
(`engine.cpp:230-261`) rather than using `core::frameSyncFor`. They happen to produce the
same alternation today, but the invariant is asserted in only one of the two.

### C4. Page-table double buffering is written on one stream and flipped on another

**[confirmed]** — `SvoManager::flushTableToGPU(stream)` writes the *back* buffer and is
called with whatever stream the caller holds: the geometry stream from
`DensityPager::makeResident` under Phase 3, the streamer stream from `VoxelStreamer`, the
async stream from `VoxelRenderManager::updateGeometryCache`'s cache-disabled branch.
`flipTables()` swaps `m_tableFront` **on the host, under a mutex**, and issues two more
flushes on the geometry stream (`svoManager.cpp:191-202`).

The host-side flip is immediate; the device-side copies are queued per stream. Within the
geometry stream this is correct by stream ordering. Across streams it is C1 again.
`[inference]`

One nuance that softens it: `markTableEntryDirty` marks the entry dirty in **both**
buffers (`svoManager.h:398-403`), so a flush issued later on the geometry stream re-copies
the same host bytes into the newly-current back buffer. The entry therefore self-heals
*one frame later*. What is unordered is the copy that made it visible *this* frame.
`[inference]`

### C5. `SvoManager`'s mutex protects the map, not the flush

**[confirmed]** — `m_mutex` guards `m_pages`, the dirty ranges and `m_tableFront`.
`m_hostPageTable` is written under it, but the `cuMemcpyHtoDAsync` reading that host
memory is issued inside the lock and completes outside it. A second thread mutating the
table while a queued copy reads the same range is not prevented by the mutex.
**[hypothesis]** — today only the main thread touches the page table during a frame, so
this may be unreachable; it becomes real the moment anything else does.

### C6. Detached asset-loader threads

**[confirmed]** — `std::thread(...).detach()` at `assetManager.cpp:127, 149, 496, 568`.
They capture `this` and a `shared_ptr<AssetHandle>`. `AssetManager::destroy()` cannot join
them. A shutdown while a decode is in flight writes into a destroyed `AssetManager`'s
queue. **[inference]** — mitigated in practice because shutdown normally happens long
after loading, and `device.flush()` precedes it, but nothing enforces it.

### C8. `PacketIoThreadPool` validated every read as a packet blob — **[fixed]**

**[confirmed, and it was found by running it]** — `runRequest` unconditionally called
`decodePacketBlob` on every completed read and dropped anything without a
`PacketBlobHeader` magic. A `.voxel` sector container carries a `VoxelBitstreamHeader`
instead, so routing sector reads through the pool ([10](10-open-questions.md) Q3 option
(a)) made **every read fail** — 91 submitted, 91 failed, a world that came up, ran stably
at vsync and drew nothing at all.

The give-away was in the log and read as something else entirely:
`Packet 1 on disk is damaged (BadMagic)`, once per sector, which is indistinguishable from
a corrupt cache directory. A format mismatch was reporting itself as file corruption.

**Fixed** by `PacketIoThreadPool::setBlobFormat(BlobFormat::Raw)` — per *pool*, not per
request, because a pool serves one hierarchy and `StreamingManager` owns its own instance.
The waterfall's pool keeps `BlobFormat::Packet` and its validation is untouched.
`[confirmed]` — `src/compute/streaming/packetIoThread.cpp`.

**Worth keeping as a lesson:** the two hierarchies share a transport now, and the transport
had an unstated assumption about its payload. Anything else routed through this pool has to
declare its format, and the failure mode if it does not is silent, total, and mislabelled.

### C7. `GpuBitstreamCache::retirePassed` blocks the host

**[confirmed]** — `cuEventSynchronize(m_fence)` before re-recording, on every cross-stream
retirement. Counted as `crossStreamFences`. A single shared `m_fence` event means every
cross-stream retirement in a frame serialises through it. **Unchanged by the spatial
path**, and the spatial path adds a caller: a compaction relocation records `lastRead =
stream` on the record it creates, so a later cross-stream overwrite of a relocated region
fences against the copy that produced it.

**[inference]** — the *rate* should fall on the spatial path rather than rise, because
containers are now uploaded from exactly one place on exactly one stream, where before two
pagers uploaded from two. Not measured.

---

## S — Scalability

### S1. Nothing about the world is actually infinite yet

Governing rule 3 says *"no structure may be sized by the world"*, but several are:

- `SvoManager` allocates a **flat page table** of `gridX * gridY * gridZ` uint32 per
  buffer, doubled, plus one flat coarse table per cascade. `[confirmed]` —
  `pageTableVram()`.
- `macroIndex(cx,cy,cz)` is a dense linear index into that grid; `inGrid()` bounds-checks
  against it everywhere. `[confirmed]` — it appears in `VirtualGeometryManager`,
  `DensityPager`, `MeshResolution` and the kernels.
- `PageKey` *is* coordinate-keyed (20-bit signed, ±524288 chunks) and is the right shape.
  The gap is that the tables it indexes are not.

The roadmap names this as "Next / 1. Spatial hash page table". Until it lands, the world
is bounded by the configured grid — 128 x 20 x 128 in `core::Engine`.

### S2. `MeshResolution::records()` is a dense-ish hash map walked every frame

`buildDrawLists` iterates every record to build `m_drawEntries`, and
`collectResidentPages` iterates them again in Phase 1. Both are O(resident chunks) per
frame. `[confirmed]`. The 72 ms → 1.4 ms occupancy-oracle fix removed the worst offender
of this shape, but the walks themselves remain.

### S3. `kPageIdMaxUnique = 4096` unique requests per frame

At high resolution with many small cascade units, the dedup list saturates and the surplus
is silently dropped (one warning, ever). This degrades the eviction ranking rather than
breaking correctness, but it is a hard ceiling on how much the feedback loop can see.
`[confirmed]` — `pageIdFeedbackPass.cpp:142-152`.

### S4. One bake at a time, globally

`VoxelizeTask::start` refuses a second bake because "the voxelizer owns one scratch pool
and one encoder". `[confirmed]`. Concurrent bakes require per-pass evaluator + encoder +
stream, which the roadmap already specifies but which is not implemented.

---

## P — Performance

### P1. `present()` flushes the queue every frame

**[confirmed]** — `graphicsDevice.cpp:118` → `d3d12CommandQueue::flush()` →
`waitForFence(signal())`. **This is the single largest structural performance item in the
engine.** Frame time is `CPU + CUDA + GPU`, strictly serial. Every double-buffered
structure in the renderer currently buys nothing.

Removing it is *not* a local change: it is what currently makes the PageID readback safe
to map during graph build, and what masks C1. Sequencing matters — fix C1 first.

### P2. Unconditional compaction

**[confirmed]** — every frame, no threshold. Quoted from source, **not re-measured**:
0.4–2.3 ms/frame typical, ~71 ms/run on `CraterLandscape`, the largest item on the GPU
Compute lane. The design rationale (a conditional compaction is a scheduling variable you
must reason about on every frame it does not run) is sound; the cost is real and scales
with what *survives*, not what died.

### P3. The estimate is a mid-frame GPU sync on a shared lowest-priority stream

**[confirmed]** — `waitForEstimate()` is `cuEventSynchronize` on the geometry stream, and
the geometry stream also carries the compaction and the layer decodes. Phase 4's ~11 ms
(quoted from the memory of a prior measurement, **not re-verified**) is that wait, not
launch overhead: the estimate queues behind everything Phase 3 put on the same stream.

The launch collapsing already done here is honest about this: one launch for the wave is
worth "about six microseconds; it is done because one launch is simpler than a run loop,
not because it is fast".

### P4. The wave-size cliff is unexplained

**[confirmed as unexplained]** — `maxChunksPerWave` at 32 measures 38 ms total / 2.0 ms
worst batch; 16 and 64 both measure ~120–128 ms total / 80 ms worst. Non-monotonic and
reproduced, mechanism unknown. Tuned for one card. See [10](10-open-questions.md) Q1.

### P5. Neither the density pager nor the coarse pager uses `GpuBitstreamCache`

**[resolved, and this entry is stale]** — closed at `7465c35`. Both pagers take an injected
ring (`DensityPager::setBitstreamCache`, `CoarsePager::setBitstreamCache`, wired in
`SimulationEngine::initializeSvo`), and 98% of pager container reads hit VRAM. The store is
what invalidates the ring, because it is the one authority on when the bytes change.

On the spatial path the question does not arise: `StreamingManager` owns the only ring and
is the only thing that uploads to it.

### P6. Every edit command synchronises the whole stream

**[confirmed]** — `applyRockModifier`, `applySphereModifier`, `applyCaveModifier`,
`removeRockModifier`, `clearAllRockModifiers` all end with
`cuStreamSynchronize(mainStream)` (`simulationEngine.cpp:629-688`). Acceptable for
discrete editor commands; unacceptable for a continuous sculpt stroke, which is what the
`AutonomousBrushManager` was designed to fix.

### P7. Frame time drifts with the OS page cache

**[confirmed by prior measurement, quoted]** — the same binary has measured 47 ms and then
36 ms on the same scene. Only back-to-back A/B runs compare. Any performance claim in this
repo that is not from a paired run should be treated as unreliable.

---

## R — Closed by the spatial streaming path

These are the entries the toroidal rewrite was aimed at, and it is now the only path. Each
says what the cost *was* and what deletes it. Where a number is quoted it is from a paired
A/B taken while both paths still existed; that comparison is no longer reproducible from
this tree.

### R1. CPU inline I/O on the tick thread — **[resolved]**

**What it was.** `SectorStreamQueue::requestDemand` took a **blocking file read inside a
geometry frame**, on the tick thread, because the caller was a `CoarsePager` fill about to
stamp a page of air over density sitting on disk. It was correct and unbudgetable:
`maxDemandReadsPerTick = 64` capped the burst, not the latency, and past the allowance the
page was filled without its layer for at least a tick (`sectorWaits`, `demandDeferred`).
`VoxelLayer::ensureSectorResident` behind it seeks a single shared `FILE*`.

**What deletes it.** `SectorStreamQueue` is **deleted from the tree**. `StreamingManager`
reads through `PacketIoThreadPool` on its own worker threads, from per-worker file handles,
against an index that is immutable after `open()`. The *reason* for the inline read is gone
as well as the read: a fill can no longer stamp air over pending bytes, because a fill is
no longer what discovers a miss — the window is filled ahead of the pager, and a pager that
finds nothing returns `Missing` and takes no page.

⚠️ **One inline read survives, unreached.** `CoarsePager::blendLayersInto` still calls
`VoxelLayer::ensureSectorResident`, which seeks a shared `FILE*` on the calling thread.
Nothing calls `blendLayersInto` — see D — but the line is there, and the queue that used to
budget it is not.

**[confirmed]** — `StreamingManager::LayerSectorStore`, `StreamingManager::sweepDirtyZones`;
`makeResidentStreamed` reaches neither `m_stream->requestDemand` nor
`layer->ensureSectorResident` (grep).

⚠️ **This is a robustness and worst-case-latency change, not a throughput one, and it
must not be sold as the latter.** [12](12-sector-io-migration.md) measured inline sector
reads at **0.21 per frame with zero deferrals** on the profiled route — on a settled
camera the inline read barely fires, and deleting it wins approximately nothing. What it
removes is the *tail*: a cold window, a teleport, or a scene larger than the layer cache,
where the read count is bounded only by what the frame happened to ask for.

**[measured 2026-08-29]** — paired A/B, one binary, back to back, `voxelized.scene`
(2.9 GB sidecar), `--exit-after-frame 400`, at the two heartbeats the run emits:

(“removed path” is the pre-cleanup fault path; it no longer exists in this tree.)

| | removed path | streaming |
|---|---|---|
| frame, settled camera | 20.01 ms | 20.00 ms |
| frame, **after the camera moved** | **49.33 ms** | **20.00 ms** |
| drawn, settled | 659 `[L0:184 L1:156 L2:160 L3:146 L4:13]` | 1077 `[L0:617 L1:282 L2:144 L3:34]` |
| drawn, after the move | 681 | 446 |
| HOLES | 0 | 0 |
| plugs | 0 | 0 |

Read carefully, because three of those rows are not what they look like:

- **The settled row is not a measurement.** The frame is vsync-locked at 20 ms on this
  scene — see [[baked-scene-frame-baseline]] — so the two paths are equal there because the
  ceiling is, not because the work is.
- **The 49.33 ms is the whole result.** That is the removed path's cascade of inline
  demand reads, CSG fills and mip builds arriving in one frame after the camera crossed
  into cold territory; the spatial path stays at the vsync floor through the same
  transition. Exactly the tail this entry predicted, and the only row where the two paths
  are doing different amounts of work per frame.
- **The `drawn` counts are not comparable and the spatial path is not "better" at 1077.**
  The two paths reach different LOD distributions: an 8^3-chunk LOD0 window fully resident
  descends to L0 near the camera, where the removed path was still drawing L3/L4 there.
  And at 446 the streaming path is showing *less* detail than the removed path's 681 while
  its reads are in flight — with 0 holes, because the traversal covers with a coarser
  ancestor. That is the designed trade: latency in place of a stall.

Streaming counters at the same moment: **91 submitted / 91 completed / 0 failed**, 82
decoded from disk, 9 completions stale (the camera moved past them mid-flight), 0 refused,
0 staging deferrals.

**[unknown]** — everything under load this scene does not produce: a window that cannot
keep up, a compaction pass firing, `decodesFromVram` on a camera that turns back. `n = 1`
per path, one scene, one card.

### R2. `fillResidency` did heavy synchronous work per neighbour — **[resolved]**

**What it was.** Phase 3 called `makeResident` eleven times per chunk, and each call could
reach: a `memset` of the page, a `TieredBitstreamStore` walk (warm arena, then the durable
waterfall tier), a whole-sector fault decoding up to 64 pages, a `CsgEvaluator` dispatch
with a program compile behind it, a `DensityCompositor` layer blend, two
`generate_brick_mip_kernel` launches, and a page-table flush — all inline, all on the
geometry stream, all inside the frame.

**What deletes it.** `makeResidentStreamed` is a lookup and a copy:

```
find(lod, ux,uy,uz)   3 modulos, 1 load, 1 compare
  miss  -> ResidencyStatus::Missing, no arena slot taken, no work scheduled
  hit   -> arena acquire + one 32 KiB cuMemcpyDtoDAsync + setPageIndexForChunk
```

The mip build goes with it: the bake writes all eleven cascades, so the pyramid over a
chunk is *streamed* rather than rebuilt from the fine page on every fault. That is two
kernel launches per chunk deleted, and nothing in the current pipeline reads
`getVoxelPool(1)` / `(2)` — only the mip kernel and the voxelizer ever wrote them.

**[confirmed]** — `DensityPager::makeResidentStreamed`,
`CoarsePager::makeResidentStreamed`; grep for `getVoxelPool(1)` reaches only
`rockModifierSystem.cpp` and `voxelizer.cpp`.

**[measured 2026-08-29]** — a 400-frame run of `voxelized.scene` on the spatial path draws
1077 chunks with **0 HOLES and 0 plugs**, so neither the missing mip chain nor the missing
CSG fill is visible as a gap. `DensityPagerStats::decodes` and `regenerations` stay at 0,
which is the assertion that nothing fell through to the fault path.

**[unknown]** — whether the mip chain's absence shows up in a *shaded* frame rather than in
the render list. The run was headless and nobody has looked at the image.

### R3. Ring eviction could drop a container the camera still wants — **[resolved]**

**What it was.** `GpuBitstreamCache` reclaims strictly by position: an entry dies when the
write cursor has advanced a full capacity past it. With variable-length containers that
means live, in-window sectors are dropped to reclaim dead bytes lying between them, and
the only remedy was a bigger ring.

**What deletes it.** Background compaction on the streaming stream evacuates the entries
the cursor is about to lap, into fresh regions ahead of it, writing new offsets into the
**back** indirection table and flipping a single index when the copies land. Readers are
never blocked and never see a half-moved table. The safety argument is arithmetic: an entry
is rescued only from the band `(capacity - 2*budget, capacity - budget]`, and a pass
allocates at most one budget, so its sources provably survive to the flip; ordinary uploads
that eat the margin **abandon** the pass instead of corrupting it.

**[confirmed]** — `GpuBitstreamCache::beginCompaction` / `pollCompaction`, tested by
`SpatialBitstreamTest.CompactionRelocatesAnAgeingEntryAndTheFlipIsWhatPublishesIt`.

**[unknown]** — whether compaction ever fires under a realistic camera, and at what copy
cost. `compactions`, `relocatedBytes` and `compactionsAborted` exist to answer that and
have never been read.

### R4. Temporal eviction replaced by spatial residency — **[resolved]**

**What it was.** Two caches with two policies: `VoxelLayerCache`'s round-robin over a
`DensityArena`, and the bitstream ring's position-based reclaim, both tuned by measurement
(the 32-sector knee, the 128 MiB ring) and both able to evict something the camera was
looking at.

**What deletes it.** In the toroidal cubes there is no policy to tune. A page leaves
because the camera left, and for no other reason; the hit rate is a function of window
size and camera speed, and both are legible. Lookup is O(1) with no map and no list.

⚠️ **Only for what the cubes actually replaced**, which is narrower than it sounds. Two
temporal mechanisms are untouched and are not debt:

- `VoxelLayerCache`'s round-robin is still how `DensityCompositor::blendLayer` acquires a
  *specific layer's* decoded page for the LOD0 composite. The cube holds baked output; the
  compositor needs a named layer's input. Different questions.
- `DensityArena` governs residency in `UnifiedPagePool` — the working set the mesher reads.
  The cube is the **source**, the pool is the **destination**; pages still leave the pool
  under capacity pressure exactly as before.

**[unknown]** — the right `pageCubeDim`. 8 is 176 MiB over eleven cascades and is a guess,
not a knee. It is `engineConfig.voxelStreaming.pageCubeDim` precisely so it can be swept.

### R5. What the streaming path does *not* do

Stated here rather than left to be discovered:

- **Multi-layer blend is gone from the far field.** `CoarsePager::blendLayersInto`
  composited every layer covering a group, with `VoxelBlendMode` and a blend radius.
  `StreamingManager::resolveSector` takes the **first** layer that has the sector and
  decodes it alone. A scene with one baked layer is unaffected; two overlapping baked
  layers will show only one at cascades 1..10. LOD0 still composites properly, through
  `DensityCompositor`. **[confirmed]** — `StreamingManager::resolveSector`.
- ⚠️ **An unbaked world has no far field at all.** Every coarse group returns `Missing`
  because nothing has written a `.voxel` for the window to read, and `CoarsePager`'s CSG
  fill is dormant. LOD0 still draws from CSG. Baking is no longer an optimisation; it is
  how cascades 1..10 get content. **[confirmed]** — `CoarsePager::makeResident`.
- **Runtime edits reach LOD0 only.** `decodeInto` (per-chunk durable) and `faultInSector`
  (banked sectors) are on the LOD0 composer path and are always allowed, so an edit shows
  up at chunk resolution. Nothing propagates it into the coarse cubes short of a re-bake,
  so an edit is invisible in the far field until the layer is baked again. **[confirmed]**
  by reading the branch.

---

## D — Technical debt / dead and vestigial code

| item | evidence | status |
|---|---|---|
| `AutonomousBrushManager` | header only, no `.cpp`, no users | **designed, unimplemented, deliberately preserved** — see below |
| `writeDurableChunk` / `encodeSectorNow` | test-only callers | **unreachable at runtime, deliberately preserved** — see below |
| `Voxelizer::voxelizeHeightmap` | unconditional `return` before the `std::thread` | dead by design (heightmaps purged) |
| `TerrainCanvas` | `SvoManager::initGlobalCanvas` returns `false` unconditionally with a warning (`svoManager.cpp:813-825`) | dormant by design — a heightfield has no CPU-side bound, so a world holding one cannot be culled exactly |
| `DensityPager::ResidencyMode::Forced` | one production caller, in `probeUnit` (debug) | effectively removed from the frame path |
| `VoxelLayerCache` (per-layer round-robin) | `DensityCompositor::blendLayer` acquires through it | **live** — LOD0 composite, not debt |
| `CoarsePager::fillGroup` / `blendLayersInto` / `decodeGroup` / `m_csg` | no callers; `makeResident` is a lookup and a copy | **dormant, preserved** — the only coarse-cascade CSG the engine has |
| `VoxelStreamer` | `update()` not called from the frame path | **dormant, preserved** — `fenceAgainst` is live, `VoxelStreamerTest` covers the ramp |
| `SVO_LEGACY_LODS = 3` mip chain, `m_smoothMeshes`, tile/cube path | still allocated and driven when `hasCachedMesh()` is false | parallel legacy representation |
| `core::Engine` / `DX12App` | never drives the geometry cache | second, divergent composition root |
| `repomix-output.xml` (6.4 MB) at repo root | — | build artefact checked in |
| `docs/dumps/voxel_engine.xml`, `docs/voxelEncoder/voxelEncoder.rar` | — | binary/dump artefacts in docs |

### ⚠️ What the streaming cleanup deliberately did NOT delete

The cleanup that removed `SectorStreamQueue` and the feature flag was scoped to *legacy
synchronous I/O*. Everything below was left standing on purpose, and a future tidy-up that
"finishes the job" by deleting it would be removing foundation, not debt:

| kept | why |
|---|---|
| `autonomousBrushManager.h` | the designed owner of continuous sculpting. Still header-only, still no users. It is the intended fix for P6 (every edit command synchronises the whole stream) |
| `writeDurableChunk` / `encodeSectorNow` | the only way density is banked back out of a page. Test-only callers today; they are the write half the ABM needs, and `faultInSector` is already their reader |
| `CsgTree` / `CsgCompiler` / `CsgEvaluator` / `VoxelGenerationSource` / `DensityCompositor` | LOD0 procedural generation and layer composition. Live, not dormant — see the LOD0 composer contract in [03](03-streaming-and-residency.md) |
| `CoarsePager`'s CSG fill and layer blend | dormant, but the only implementation of coarse-cascade CSG. An unbaked world's far field has no other conceivable source |
| `VoxelStreamer` | dormant on the frame path; keeps a live `fenceAgainst` and a tested desired-set/priming implementation |
| `VoxelLayerCache` | live: the LOD0 composite acquires through it |

The two halves of that list differ. `CsgEvaluator` and `VoxelLayerCache` are **live** and
run every frame a chunk falls outside a baked footprint. The ABM, the durable-write pair
and `CoarsePager`'s fill are **dormant**: they compile, they are not called, and they are
kept because deleting them would delete the design.

**Divergences from `ARCHITECTURE_ROADMAP.md` worth flagging explicitly:**

- Rule 1 says the editor "may not fault a chunk in". `VirtualGeometryManager::probeUnit`
  does exactly that with `ResidencyMode::Forced` — but it is a debug tool that documents
  itself as such, and it synchronises inline.
- Rule 3 (infinite world) is not met by the page tables. See S1.
- Rule 8 (no heavy task in the render loop) holds for voxelization and I/O, but the
  per-frame unconditional compaction (P2) and the estimate wait (P3) are both work whose
  cost scales with how much was asked for. The inline demand read (R1) was a third; it is
  gone, and P2/P3 remain untouched.
- Rule 3 (infinite world) is *closer* on the spatial path but not met. The toroidal cubes
  are sized by the window and not by the world — a genuine instance of "no structure may be
  sized by the world" — but `SvoManager`'s flat page tables and the dense `macroIndex` are
  untouched, and they are what actually bounds it. See S1.

# 09 — Architectural risks, technical debt, performance

Ordered by severity within each class. Every entry says what was read, what follows from
it, and what is *not* established.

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

### C7. `GpuBitstreamCache::retirePassed` blocks the host

**[confirmed]** — `cuEventSynchronize(m_fence)` before re-recording, on every cross-stream
retirement (`gpuBitstreamCache.cpp:82`). Counted as `crossStreamFences`. A single shared
`m_fence` event means every cross-stream retirement in a frame serialises through it.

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

**[confirmed]** — only `VoxelLayerCache::initialize` calls
`m_decoder.setBitstreamCache(&m_bitstreams)` (`voxelLayerCache.cpp:45`).
`DensityPager::m_decoder` and `CoarsePager::m_decoder` therefore re-upload every container
through their own pinned staging ring on every fault. **[inference]** — this is exactly the
upload the cache was built to delete, and it is the largest remaining transfer on the
density path.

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

## D — Technical debt / dead and vestigial code

| item | evidence | status |
|---|---|---|
| `AutonomousBrushManager` | header only, no `.cpp`, no users | designed, unimplemented |
| `writeDurableChunk` / `encodeSectorNow` | test-only callers | unreachable at runtime |
| `Voxelizer::voxelizeHeightmap` | unconditional `return` before the `std::thread` | dead by design (heightmaps purged) |
| `TerrainCanvas` | `SvoManager::initGlobalCanvas` returns `false` unconditionally with a warning (`svoManager.cpp:813-825`) | dormant by design — a heightfield has no CPU-side bound, so a world holding one cannot be culled exactly |
| `DensityPager::ResidencyMode::Forced` | one production caller, in `probeUnit` (debug) | effectively removed from the frame path |
| `SVO_LEGACY_LODS = 3` mip chain, `m_smoothMeshes`, tile/cube path | still allocated and driven when `hasCachedMesh()` is false | parallel legacy representation |
| `core::Engine` / `DX12App` | never drives the geometry cache | second, divergent composition root |
| `repomix-output.xml` (6.4 MB) at repo root | — | build artefact checked in |
| `docs/dumps/voxel_engine.xml`, `docs/voxelEncoder/voxelEncoder.rar` | — | binary/dump artefacts in docs |

**Divergences from `ARCHITECTURE_ROADMAP.md` worth flagging explicitly:**

- Rule 1 says the editor "may not fault a chunk in". `VirtualGeometryManager::probeUnit`
  does exactly that with `ResidencyMode::Forced` — but it is a debug tool that documents
  itself as such, and it synchronises inline.
- Rule 3 (infinite world) is not met by the page tables. See S1.
- Rule 8 (no heavy task in the render loop) holds for voxelization and I/O, but the
  per-frame unconditional compaction (P2) and the estimate wait (P3) are both work whose
  cost scales with how much was asked for.

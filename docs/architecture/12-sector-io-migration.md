# 12 — Sector I/O: measured baseline, and the migration onto the packet workers

> ⚠️ **SUPERSEDED IN PART, 2026-08-29.** Part 2's proposal has landed, in a different shape:
> sector reads go through `PacketIoThreadPool` via `StreamingManager::LayerSectorStore`
> (an `IPacketStore` over the `.voxel` sidecars) rather than behind a new `IBlobSource`,
> and `SectorStreamQueue` — which Part 2 planned to change — is **deleted**. Part 1's
> measurements stand and are the reason the 0.21-reads-per-frame caveat is repeated in
> [09](09-risks-and-debt.md) R1. Read Part 2 as design history, not as a plan.

This document answers [10](10-open-questions.md) **Q3** and is the first in this pack whose
runtime numbers were **re-measured rather than quoted**. Everywhere else the pack reproduces
figures from source comments with their attribution; here every number comes from a profiler
dump taken for this document, and the command that produced it is given.

It is also the first pack document that is partly **normative**. Part 1 is descriptive and
belongs to the pack proper. Part 2 is a proposal — it describes code that does not exist —
and is flagged as such throughout.

## Provenance

Measured 2026-08-29 against `develop` at `d04448a`, release preset, on
`F:\AI\scenes\voxelized_rebake.scene` (2,780.99 MiB sidecar, 3,674 sectors, grid
128x20x128).

```
EditorApp.exe --scene <path> --exit-after-frame <N> --profile-dump <out>
```

The profiler ring holds **120 frames**, so `--exit-after-frame` selects the window:
`400` captures the streaming burst (frames 280-399, camera crossing from the ground
waypoint toward mid-range), `900` captures the settled camera (780-899, high altitude).
Both runs reported 1,912 dropped events — scope *ordering* is sound, third decimals are
not.

⚠️ Per **P7**, frame time drifts with the OS page cache. These two captures are from
separate runs of the same binary and are compared here only for *shape*, not as a paired
A/B. Any claim below that rests on a difference between the two windows is labelled
`[inference]`.

---

## Part 1 — Where the CPU actually goes (descriptive)

### 1.0 The table

All values are milliseconds per frame on the **Main Thread** lane unless noted.

| scope | burst avg | burst max | settled avg |
|---|---:|---:|---:|
| `VoxelWorld::extractForCamera` | 10.69 | 76.60 | 2.50 |
| ├ `updateGeometryCache` | 4.97 | 64.46 | 0.31 |
| │ ├ `Phase 4: mesh` | 3.13 | 45.09 | ~0 |
| │ ├ `Phase 3: residency` | **1.40** | **18.67** | **0.0005** |
| │ ├ `Phase 1: build queues` | 0.32 | 0.58 | 0.21 |
| │ └ `Phase 2: zip the batch` | 0.0008 | 0.002 | 0.0004 |
| ├ `Waterfall::update` | 1.79 | 5.69 | 1.22 |
| ├ `extractRenderData` | 1.46 | 2.29 | 0.90 |
| │ ├ `Resolution::buildDrawLists` | 0.60 | 1.04 | 0.57 |
| │ └ `buildVistaRenderList` | 0.84 | 1.47 | 0.32 |
| └ `VoxelStreamer::update` | — | — | 0.009 |
| `Editor UI (build)` | — | — | 0.48 |
| **Render lane** · `Present + flush` | 14.03 | 16.91 | 16.60 |
| **GPU Graphics** · `Scene` | — | — | 0.54 |
| **GPU Compute** · `Compact blocks` | 1.37 | 10.50 | *(idle)* |
| **GPU Compute** · `Sector decode` | 0.15 | 0.41 | *(idle)* |

CPU frame average: **25.53 ms** burst, **19.83 ms** settled.

The GPU Compute lane is **absent entirely** from the settled capture — nothing meshed,
nothing decoded. `[confirmed]`

### 1.1 `fillResidency` is not the bottleneck

`[confirmed]` — `Phase 3: residency` costs **0.0005 ms/frame** settled and **1.40 ms**
in the burst. It is a quarter of what `Phase 4: mesh` spends in the same window, and
5.5% of the burst CPU frame.

The 11-page neighbourhood is real and is exactly 11: `gatherResidencyNeighbourhood`
emits the 8 corners of a 2x2x2 block plus 3 negative-axis neighbours
(`virtualGeometryManager.cpp:699-715`). `[confirmed]`

What keeps it affordable is the per-frame dedup set. Cumulative over 900 frames:

```
[Editor] Geometry residency: 80083 acquires for 194757 requests
         -- 2.43x collapsed by the per-frame set, 39 refusals
```

Allocation inside the loop is already handled: `m_residencyScratch`, `m_densityFilled`
and `m_densitySeen` are members that are cleared rather than rebuilt
(`virtualGeometryManager.h:671-679`), so bucket arrays survive the frame. `[confirmed]`

**The per-request cost is the anomaly.** In the burst window the fixture issued roughly
925 residency requests per frame against 1.40 ms — about **1.5 µs per request**, which is
far too expensive for a hash probe. That points inside `makeResident` rather than at the
loop, and §1.4 finds a concrete reason. `[inference]`

### 1.2 The GPU is idle because of vsync, not CPU starvation

`[confirmed]` — `settings.vsync = true` (`editorApp.cpp:119`). The GPU draws the scene
in **0.54 ms** while `Present + flush` blocks the Render lane for **16.60 ms**, which is
the 60 Hz period.

Consequence for any optimisation aimed at this frame: below roughly 16 ms of CPU frame
time, removing CPU work buys **latency and headroom, not frames**. In the burst window the
CPU frame (25.53 ms) does exceed the vsync period, so work removed there is visible.
`[inference]`

### 1.3 Inline sector I/O barely fires on this route

Cumulative after 900 frames:

```
[Editor] Sector stream: 192 demand / 77163 prefetch asked | 73574 already in L2,
  3143 coalesced, 0 never baked, 0 promoted | 595 read [L0:308 L1:129 L2:62 L3:35
  L4:19 L5:7 L6:7 L7:7 L8:7 L9:7 L10:7] (192 inline for the render path,
  0 deferred), 0 failed, 3120 coarse refills | queue 0 demand + 0 prefetch
```

**192 inline demand reads across 900 frames** — 0.21 per frame — and *zero* deferred. The
allowance is 64 per tick (`maxDemandReadsPerTick`, `voxelStreamer.h:44`); it was never
approached. The radial prefetch is absorbing the load: 95% of its 77,163 requests were
already in L2. `[confirmed]`

⚠️ **This is route-specific and must not be generalised.** The headless flight is a fixed
three-waypoint route and the sidecar is on the NVMe volume; both flatter the inline path.
At an average 775 KiB per sector a saturated tick could still stall on ~50 MB of reads. A
faster traversal, a cold page cache, or the spinning volume would raise demand reads. What
this measurement establishes is that **inline I/O is not what is costing the frame today**,
not that it is safe in general. `[confirmed as scoped]`

### 1.4 A desync check fires 21.6x/frame inside the residency path

`[confirmed]` — in a 400-frame run, **8,638 of 9,015 log lines (96%)** are:

```
[error] [CoordinatorResidency] chunk 89150 is resident in the ledger and not
        in the arena -- the two have drifted
```

across 8,618 distinct chunks. The producing sequence is Phase 3's own two-step:

1. `applyOperations` calls `m_pages->planResidency(m_densityNeeded, ...)`
   (`virtualGeometryManager.cpp:797`), which ends in `m_budget.applyOperations(out)`
   (`globalPageManager.cpp:124`) and **grants pages in the ledger**.
2. `fillResidency` then calls `makeResident` per chunk
   (`virtualGeometryManager.cpp:850`), reaching `DensityArena::acquire`, whose own
   `slotOf(macroIdx)` has bound nothing yet (`densityArena.cpp:125`).
3. `chooseSlot` asks the ledger, finds the key resident, logs drift
   (`coordinatorResidency.cpp:57`), then returns `m_pages->pageOf(key)` and proceeds
   correctly.

So the ledger legitimately leads the arena *within a frame*, and the check cannot
distinguish that from the genuine drift it was written for — the case where the arena
loses a slot the ledger still holds, chunks read resident forever and nothing is evicted.
`[inference — the benign path is confirmed by reading; that no genuine drift is also
occurring is not established]`

**It is not free.** `Logger` installs three *synchronous* sinks — stdout, a file, and
`msvc_sink_mt`, which is an `OutputDebugString` kernel call that serialises process-wide
(`logger.cpp:12-16`). This fires ~21.6 times per frame from inside the residency hot path.
It is a plausible share of the 1.5 µs per request in §1.1 `[hypothesis — not isolated by
an A/B]`, and it certainly makes the log useless for diagnosing anything else.

**Proposed risk entry — C8.** See "Changes to other pack documents" below.

### 1.5 Ranked

| cost | burst ms/frame | status |
|---|---:|---|
| `Phase 4` mid-frame GPU sync | 3.13 | risk **P3**, documented |
| `Waterfall::update` for a tier that decodes nothing | 1.79 | risk **C2**/**Q3**, pure overhead |
| Draw-list walks | 1.44 | risk **S2**, documented |
| `Phase 3` residency, incl. the log storm | 1.40 | partly self-inflicted — §1.4 |
| GPU compaction (`Compact blocks`, CUDA lane) | 1.37 | risk **P2**, confirms the quoted range |
| Inline sector reads | <0.01 | not hot on this route |

**P3 correction.** The pack quotes Phase 4 at "~11 ms" from a prior measurement, explicitly
not re-verified. This capture measures **3.13 ms avg / 45.09 ms max** in the burst and
~0 settled. The mechanism in P3 is unchanged; the magnitude is window-dependent and the
quoted figure should be read as a peak, not an average. `[confirmed]`

**P2 confirmation.** `Compact blocks` measures 7.45 ms per invocation, 22 invocations over
120 frames, **1.37 ms/frame** — inside the 0.4–2.3 ms/frame the pack quotes. `[confirmed]`

---

## Part 2 — Routing sector reads onto the packet workers (proposal)

**Status: proposed. None of this code exists.** Q3 is settled in favour of option (a) —
route sector reads through the packet pool and keep both hierarchies — on the stated
premise that the `AutonomousBrushManager` will be implemented, so the packet path is not
deletable.

### 2.1 Why the read is inline, and what deferring cost

The inline read is load-bearing, not an oversight. `sectorStreamQueue.h:93-99` says so, and
**I19** in [08](08-invariants.md) is the invariant it protects. Deferring it once already
dropped L4 from **180,846 to 7,650 drawn vertices**.

The mechanism is that lateness gets recorded as an answer:

```
read deferred  ->  page filled without its layer  ->  stamped as a complete fill
               ->  mesher measures 0 vertices     ->  m_emptyPairs.insert(key)
               ->  VistaRenderManager KnownEmptyFn reports "covered"
               ->  nothing ever asks again
```

Two thirds of the defence already exists. `CoarsePager::makeResident` takes `outWaiting`
from `blendLayersInto` and writes `m_pageFillGen[page] = waiting ? 0ull : m_fillGeneration`
(`coarsePager.cpp:259-265`), so an incomplete fill is redone rather than trusted.
`[confirmed]`

What is missing is the link to the mesher. The page is still installed in the page table,
the chunk is still meshed, and the empty verdict is still memoised at
`virtualGeometryManager.cpp:1516`. And the landing side is only half-wired:
`announceLanded` reaches `CoarsePager::invalidateGroupFill`
(`sectorStreamQueue.cpp:137-155`) and **stops there** — it never reaches
`VirtualGeometryManager::forgetEmptyPairs` (`virtualGeometryManager.cpp:368`), the one
function that both erases the memo and bumps the generation so an in-flight bake cannot
publish a stale empty verdict against replaced content. `[confirmed]`

### 2.2 The answer to I19: refuse the operation, do not annotate it

The obvious design is a third page state the mesher learns to read. The cheaper and safer
one is to never let the mesher see a pending unit — which the frame already knows how to
do.

`fillResidency` returning `false` causes `applyOperations` to call `withhold(op)` and drop
the **whole** operation, victim included (`virtualGeometryManager.cpp:850-855`). Nothing is
meshed, nothing is published, `m_emptyPairs` is never touched, the chunk keeps the geometry
it was drawing, and Phase 1 asks again next frame. That is exactly the "an operation is a
pair" semantics already pinned by `VirtualGeometryFrameTest`. `[confirmed]`

```
blendLayersInto            CoarseResidency        fillResidency        applyOperations
outWaiting = true    ->    ::Pending         ->   returns false   ->   withhold(op)
                                                                       no mesh, no memo
                                                                             |
   Phase 1 asks again next frame — ticket already coalesced in m_queued  <---+

   on landing:  announceLanded -> forgetEmptyPairs + markStale
```

So the third state lives in the pager's return enum, which has one caller — not in the
mesher, the vista's `KnownEmptyFn`, the hole audit and the draw-list builder, *each* of
which collapsing three answers into two is the class of bug that has already cost this
engine three separate defects (see **I19** and the three-answer rule in
[08](08-invariants.md)).

### 2.3 Blockers, in the order they must be resolved

| blocker | where | resolution |
|---|---|---|
| **race** — `VoxelLayerFile` holds one `std::FILE*` and reads with `_fseeki64` + `fread`. Two workers corrupt each other's file position. | `voxelLayerFile.h:85`, `voxelLayerFile.cpp:373` | Per-worker handle, or `ReadFile` with an `OVERLAPPED` offset. A mutex works but serialises the pool — still a win, since the goal is getting off the tick thread, not parallel bandwidth. |
| **race** — `SectorBitstreamStore::putSector` and the layer's arena have no lock and are tick-thread-owned. | `sectorBitstreamStore.h:52`, `voxelLayer.cpp:192` | Workers return **bytes only**; the tick thread does `putSector` and `announceLanded` during the drain. Keeps the arena single-threaded. |
| **coupling** — the pool is typed to `IPacketStore` and addresses work by `uint32_t packetIndex`; a sector is `(layerUuid, lod, sectorIndex)`. | `packetIoThread.h:65,72` | Extract the transport — §2.4. |
| **scratch** — `VoxelLayer::m_faultBytes` is one shared buffer; N workers cannot share it. | `voxelLayer.cpp:187` | Already solved: `IoCompletion::payload` is owned per ticket. |

### 2.4 Proposed class changes

```
NEW     IBlobSource                       // pure virtual, replaces IPacketStore in the pool
        |- bool readBlob(BlobId, std::vector<uint8_t>& out)
        \- BlobId = { uint64_t owner; uint32_t lod; uint32_t index; }

CHANGE  PacketIoThreadPool -> IoThreadPool
        |- start(IPacketStore* -> IBlobSource*, threadCount)
        |- submitRead(uint32_t packetIndex -> BlobId, generation)
        \- IoCompletion.packetIndex -> BlobId        // payload/ok/missing unchanged

NEW     VoxelLayerBlobSource : IBlobSource          // adapts VoxelLayerRegistry
        \- readBlob() -> layer->file().readSector(...)      // must become reentrant

NEW     PacketStoreBlobSource : IBlobSource         // adapts the existing IPacketStore
        \- keeps WaterfallStreamer on the same pool, behaviourally unchanged

CHANGE  SectorStreamQueue
        |- setIoPool(IoThreadPool*)
        |- beginTick(budget)   + drains completions FIRST
        |- enqueue()             inline read branch -> submitRead
        \- onCompletion()      + putSector + announceLanded, on the tick thread

CHANGE  enum CoarseResidency
        \- + Pending           // joins ArenaFull/Invalid as a fillResidency refusal

CHANGE  SectorStreamQueue::announceLanded
        \- + landed callback -> VirtualGeometryManager::forgetEmptyPairs
                              + MeshResolution::markStale
```

### 2.5 Modification points

Each row is independently testable.

| # | file and anchor | change |
|---:|---|---|
| 1 | `voxelLayerFile.cpp:373` `readSector` | Make reentrant — per-caller handle or positioned read. **Do this first**; everything else is unsafe until it lands. Device-free test. |
| 2 | `packetIoThread.h:61-86` | Introduce `IBlobSource`/`BlobId`; retype `submitRead` and `IoCompletion`. Add `PacketStoreBlobSource` so the `PacketIo` and `Waterfall` suites stay green unchanged. |
| 3 | `sectorStreamQueue.cpp:51-68` | Replace the inline `ensureSectorResident` branch with `submitRead`. Keep `m_demandBudget` as a submission cap. Return value becomes "queued", not "readable now". |
| 4 | `sectorStreamQueue.h:99` `beginTick` | Drain completions *before* the tick's consumers. Ordering is already correct: `VoxelStreamer::update` precedes `updateGeometryCache` inside `extractForCamera` (`editorVoxelWorld.cpp:1813-1826`). |
| 5 | `voxelLayer.cpp:178-199` | Split `ensureSectorResident` into a submit half and an `acceptSector(lod, index, bytes)` half that does `putSector` on the tick thread. |
| 6 | `coarsePager.h`, `coarsePager.cpp:259-265` | Add `CoarseResidency::Pending`; return it when `waiting` is set. Keep `m_pageFillGen[page] = 0` — second line of defence. |
| 7 | `virtualGeometryManager.cpp:739` | Add `Pending` to the `refused` predicate in `fillResidency`, counted separately from `residencyRefusals` so the heartbeat distinguishes "waiting on disk" from "arena full". |
| 8 | `sectorStreamQueue.cpp:137-155` `announceLanded` | **The load-bearing edit.** Add a landed callback alongside `invalidateGroupFill` reaching `forgetEmptyPairs` + `markStale` for every chunk under the sector. Without it the async path reproduces the 180,846 -> 7,650 regression. |
| 9 | `voxelStreamer.cpp:138-140` | Wire the pool; keep `service()` for the prefetch queue, which can stay lower priority on the same workers. |

### 2.6 The regression test this needs

The failure mode is silent and route-dependent, so it must be pinned **device-free before
the change lands**: a fixture where a demand read is *forced* to defer, asserting that the
unit is neither meshed nor entered into `m_emptyPairs`, and that after the completion
drains the unit is asked for again. `LayerOccupancyTest` and `VirtualGeometryFrameTest` are
the right homes. Drawn-vertex counts per cascade are the acceptance number — 180,846 at L4
is the figure to hold.

⚠️ A new suite is invisible to `ctest` until a build regenerates `CTestTestfile.cmake`.
Build, then test.

### 2.7 Sequencing

1. **Fix the §1.4 desync check** (`coordinatorResidency.cpp:57`). Nearly free, removes
   ~21.6 synchronous triple-sink log calls per frame from inside the path being changed,
   and restores the log as an instrument. Everything below is easier to measure once it is
   gone.
2. **Land edits 1 and 2** — reentrant reads and the `IBlobSource` extraction. Pure
   refactors, existing test cover, no behaviour change.
3. **Land edit 8 before edits 3-7.** Wiring the landed callback while reads are still
   inline is a no-op in production, and it makes the async switch reversible: if it
   regresses, the cause is isolated to the submission change.
4. **Then switch the submission path** and measure on a route that actually stresses it —
   a faster traversal or a cold page cache, **back-to-back A/B in one sitting** (P7).

### 2.8 What this buys, stated honestly

On the fixture and route measured in Part 1, **this migration will not make the frame
faster**. §1.3 measured 0.21 inline reads per frame and zero deferrals. What it buys is the
removal of a worst-case stall that this route does not provoke, and independence from disk
latency for routes that do.

That is a robustness argument and a precondition for the ABM, not a throughput one. If the
goal is a faster frame today, **P3** (3.13 ms) and `Waterfall::update` (1.79 ms, decoding
nothing) are both larger and both already documented.

---

## Changes to other pack documents

These are proposed edits to keep the pack coherent; they are listed here rather than
applied silently so the diff is reviewable.

| document | change |
|---|---|
| [09](09-risks-and-debt.md) | **Add C8** — "The `CoordinatorResidency` desync check cannot distinguish Phase 3's plan-then-bind from real drift", per §1.4. A correctness/diagnostics item that also has a performance cost. |
| [09](09-risks-and-debt.md) **P3** | Magnitude updated: 3.13 ms avg / 45.09 ms max measured, against the quoted "~11 ms". Mechanism unchanged. |
| [09](09-risks-and-debt.md) **P2** | Confirmed by fresh measurement at 1.37 ms/frame. |
| [10](10-open-questions.md) **Q3** | Answered — option (a), on the stated ABM premise. Points here. |
| [README](README.md) | Reading order and the relationship table gain this document. |

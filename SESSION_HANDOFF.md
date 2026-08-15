# Session Handoff — Voxel Engine Roadmap

**Last updated:** 2026-08-15, end of shift 12
**Branch:** `develop` · **Last commit:** `d6b6eee` (shift 11's handoff)
**Build:** clean, zero `/W4` warnings · **Tests:** 27/27 ctest entries pass
**Uncommitted:** shifts 12's work (see §0.2), plus the shift-11 tree it was built on.

**The Cubes refactor is built and drawing. The VRAM is NOT yet reclaimed, and §4a says
exactly what still stands between here and it — one of the two remaining items is a
data-loss hazard, not a tidiness item.**

**Shift 12 read §4a's premise and found it half wrong in a way that matters: the geometry
cache is not what a SmoothMesh scene is drawn from. See §0.2 — it is the single most
useful thing in this document for the next person.**

---

## 0. Orientation

**The roadmap's vocabulary does not match the codebase.** Before searching for things
that are not there:

| Roadmap term | What it actually is |
|---|---|
| `VoxelMesher` | does not exist. Meshing is `MeshBuilder` + `VoxelBakePipeline` + `mc.cu` |
| "Density View" | the density arena — now implemented as `DensityArena` (§3b) |
| "Flood-Fill seed support" | **already implemented**, landed in `c972461` |

The authoritative plan is **`docs/virtualVoxelPaging/design.md`** (tiers in
`docs/packetStreaming/design.md`). The roadmap's 6 phases are a different slicing of the
same work; where they disagree, the design docs have measured numbers behind them.

### 0.1 ⚠️ The answer to open question §6.3, and what it changed

**A freeform sculpt brush IS planned. The compressed bitstream IS the save format.**
(Given by the developer at the start of shift 3.)

This is not a detail — it changes the *class* of the arena's eviction bug:

| | While the CSG registry was the authority | Now |
|---|---|---|
| Evicting an unencoded dirty page | costs a rebuild from the registry | **destroys user work, silently** |
| A missing bitstream | recoverable, never fatal | **is the data** |
| Eviction | a ranking problem | an **eligibility** problem |

So `DensityArena` treats a dirty slot as *ineligible*, not as a worse candidate, and
answers pressure with "encode first, ask again" (`AcquireStatus::Full`) rather than
spilling. Anything built on top of it must preserve that. The recovery path in design
§3.4 ("a missing or stale bitstream is never fatal") **is now false for brush-authored
density** and should be read as applying only to CSG-derived chunks.

### 0.2 ⚠️ THREE POOLS, AND ONLY ONE OF THEM DECIDES WHAT APPEARS ON SCREEN

Shift 12 was asked to fix "large spheres fail to render because the cache is too small".
The cache was indeed too small and fixed in the source — and it is **not what a SmoothMesh
scene draws from**. Three different pools were being confused with one another, including
by this document:

| Pool | Sized by | What it is | Drawn from? |
|---|---|---|---|
| `VoxelMeshCache` mesh pool | `voxelMemory.meshPoolMB` | baked MC vertices, kept between frames | **No — nothing reads it yet** |
| `VoxelMeshCache` shell pool | `voxelMemory.cubesPoolMB` | baked Cubes instances | Yes, in Cubes mode |
| Smooth pool (`m_dxSmoothVertexPool`) | `voxelMemory.smoothPoolMB` | re-meshed **every frame** by `extractSmoothMesh()` | **Yes — this is the SmoothMesh picture** |

**The cached MESH is baked and never drawn.** `buildDrawLists()` fills `m_drawLists` every
frame and nothing consumes them; `IndirectVoxelPass` reads the shell commands only, and the
smooth path issues a direct `DrawIndexedInstanced` out of the per-frame pool. So in Mesh
mode the cache currently costs VRAM and contributes nothing to the image. That is step 3 of
§4's plan (the draw rewire) still outstanding for the mesh half — the Cubes half of it
landed in shift 7–9.

Which means the user's symptom was the **smooth pool**: it was fixed at `maxMcCells * 15`
= 983,040 vertices ≈ 60 MiB, a figure chosen when that budget was reserved *per LOD* and
never revisited after the pool became shared. Past it `VramBudgetManager` coarsens and then
culls chunks, so a large sphere loses its far chunks and looks **partly meshed rather than
broken** — there is nothing on screen that points at a budget.

All three are now settings (§0.3). The default smooth pool is 256 MB, a 4.3× raise.

### 0.3 Completed in shift 12 — exclusive caching, live budgets, the profiler

**1. ONE REPRESENTATION IS CACHED, NEVER BOTH.** `VoxelMeshCache::initialize()` now accepts
zero for *either* pool (both zero is refused). `VoxelRenderManager::cachePoolSizes()` is the
single place that decides, and it reads `m_renderMode`: Mesh mode allocates vertices only,
Cubes mode instances only. `VoxelBakePipeline` grew `meshEnabled()` mirroring
`cubesEnabled()`, and MeshBuilder, the per-slot MC scratch, the estimate launches, the
readback and the meshing dispatch all hang off it.

> **`SmoothMesh` is now the default render mode**, in `GlobalVoxelSettings`,
> `toVoxelRenderMode()` and `VoxelRenderManager`. Cubes is the diagnostic view.

**2. THE BUDGETS PERSIST AND APPLY LIVE.** New `core::EngineConfig` (`engineConfig.json`,
written beside `imgui.ini` in the content root) holding `core::VoxelMemoryBudget`:
`meshPoolMB` / `cubesPoolMB` / `smoothPoolMB`. The Geometry Cache panel edits a draft and
"Apply and save" writes the file *and* schedules the reallocation — there is no separate
Save to forget. Resize is by **re-allocation with no migration**, which is the developer's
decision from §4 carried out literally: destroy the pool, build a new one, let the bake
re-fill it.

**Rebuilds are DEFERRED to the top of `updateGeometryCache()`** and nowhere else. They free
DX12 buffers CUDA has imported and a recorded command list may still name; that function is
the one point in the frame with a fence pair in hand. `setRenderMode()` therefore only sets
a flag — it is called from inside the sim tick.

The cache and the smooth pool carry **separate pending flags**, because raising the smooth
budget must not drop every cached chunk (several visible seconds of re-baking for an
unrelated setting).

**3. THE WIZTREE PROFILER.** Squarified treemap in the Geometry Cache panel, area = a
block's reserved VRAM, with the solid band showing what the bake asked for so the
size-class round-up is visible to scale. Grouped two-level by chunk, four colour modes,
freeze, per-block tooltip (chunk coords, LOD, representation, bytes, state, generation).
`src/editor/treemapLayout.{h,cpp}` is deliberately ImGui-free so the test binary can compile
it — `TreemapLayout` asserts area proportionality, non-overlap, containment, and aspect
ratio against a slice-and-dice reference.

> **⚠️ Colour is NOT procedural-layer attribution, and cannot be yet.** Nothing between a
> layer and a cached block records which layer contributed it: `ProceduralLayerComponent`
> composites into the terrain canvas, the canvas becomes density, and a chunk's density is
> the composite of the whole stack — for most chunks the honest answer is "several". The one
> available signal (which layers' `BakeRect`s cover the column) answers a different question
> and a map presenting it as attribution would be confidently wrong. Real attribution needs
> a layer id carried through the bake.

#### Two bugs found by building it, both of which would have eaten the win

1. **`getPersistentBuffer()` matched on the NAME and ignored the description.** Requesting a
   resized pool under an existing name returned the *old* buffer, which the caller then
   imports into CUDA for the number of bytes it asked for — a mapping past the end of the
   allocation, corrupting whatever D3D12 put next. Fixed to retire and rebuild on a desc
   mismatch, mirroring `getPersistentTarget()`. `PersistentBufferTest` covers both
   directions.
2. **A persistent buffer is never released, so "stop asking for it" is a leak.** Switching
   Mesh→Cubes simply stops looking up `VoxelMeshCachePool`, leaving 512 MiB allocated under
   a name nobody queries again — invisible from inside the cache, whose every counter reads
   zero. New `releasePersistentBuffer(name)`; `VoxelMeshCache::destroy()` calls it (CUDA
   import first, then the buffer). `CacheRebuildTest.SwitchingRepresentationsReleasesTheOtherPool`
   is the guard.

Also fixed in passing: a dropped bake job discarded its mesh blocks but not its **shell**
blocks — a per-session leak that was invisible while the shell pool was 32 MiB of slack.

#### New tests (3 ctest entries, +12 cases)

```
EngineConfig     device-free   missing/malformed file, partial keys, clamp on load AND save
ExclusiveCache   GPU           MeshOnly/CubesOnly bake correctly; cubes match the per-frame
                               oracle with no vertex pool; pool handoff and resize; both-zero refused
ViewportResize   D3D12         + PersistentBufferTest (the two bugs above)
```

#### ⚠️ What shift 12 did NOT verify

**The live rebuild has never been driven through the UI.** Startup is verified end to end
against a real editor run (config file → 320 MB cache / 512 MB smooth pool in the log, no
Cubes pool in Mesh mode). The *rebuild* path is covered only at the resource level by
`CacheRebuildTest`; nothing has pressed "Apply and save" in a running editor, and nothing
has switched render mode with the cache up. Both go through the same two functions, so the
risk is concentrated: **do that first next shift.** Expect a visible re-bake, and note that
`VoxelBakePipeline::destroy()` drains its stream — the rebuild costs one synchronous stall.

#### Files touched this shift

```
src/core/engineConfig.{h,cpp}            NEW — the persisted budget, device-free
src/compute/svo/voxelMeshCache.{h,cpp}   either pool optional; pools handed back on destroy
src/compute/svo/voxelBakePipeline.{h,cpp} meshEnabled(); shell blocks freed on the drop path
src/compute/svo/voxelRenderManager.{h,cpp} bringUp/tearDown/rebuild x2, budget, exclusivity
src/rhi/memory/renderTargetManager.{h,cpp} desc-aware persistent buffers; releasePersistentBuffer
src/compute/simulationEngine.{h,cpp}     budget + initial render mode threaded through
src/core/engineContext.h                 GeometryCacheBlock, budget query/apply hooks
src/scene/sceneComponents.h              SmoothMesh is the default render mode
src/editor/treemapLayout.{h,cpp}         NEW — squarified layout, ImGui-free
src/editor/editorUI.{h,cpp}              budget controls + the treemap
src/editor/editorVoxelWorld.{h,cpp}      config load/save, the hooks, startup sizing
tests/suites/test_engine_config.cpp      NEW
tests/suites/test_treemap_layout.cpp     NEW
tests/suites/test_mesh_cache.cpp         exclusivity + rebuild fixtures
tests/suites/test_viewport_resize.cpp    PersistentBufferTest
CMakeLists.txt, cmake/ProjectSources.cmake  registrations, 3 new ctest entries
build_release.bat, run_tests.bat         NEW — the vcvars wrappers §5 describes
```

**Proposed commit message** (unconfirmed — `CLAUDE.md` requires developer sign-off):

```
feat(voxel): cache one representation, size the pools from a config, map them
```

---

## 1. Status

| # | Phase | Status |
|---|---|---|
| 1 | Zero-VRAM freeze & on-the-fly decoding | **Mechanism complete; Cubes cached and drawing.** Pager still detached — §4a lists the two remaining blockers, one of which is a data-loss hazard |
| 2 | Frustum culling for procedural primitives | Not started |
| 3 | Hybrid mesher (heightmap + voxels) | Not started |
| 4 | Data-driven live icons & UI scaling | Not started |
| 5 | "WizTree-style" geometry cache profiler | **Done** (shift 12). Layer attribution deliberately not attempted — §0.3 |
| 6 | Per-LOD geometry cache configuration | **Per-REPRESENTATION done** (shift 12): live, persisted, resize-by-reallocate. Per-LOD budgets still not started |

**Scope reality, so the next shift plans against it rather than discovering it:** Phase 1
is steps 4 + 5b of the paging design. Shifts 2 and 3 completed everything that can be
built and tested *in isolation*. What remains is the one part that cannot: a cross-cutting
change to `SvoManager`, `RockModifierSystem`, `VoxelBakePipeline` and `VoxelRenderManager`
that only works when all of it lands together. That is a shift of its own, and it should
not be started unless there is room to finish it — a half-migrated page table is the one
state from which nothing else can proceed.

---

## 2. Completed in shift 2 (committed, `e52ab5e`)

- **`VoxelDecoder` per-call stream** and **page indirection** — `decodeBatchAsync(..., pageIndices = 0, stream = nullptr)`; the kernel scatters chunk *i* to `page_indices[i]`, null keeps the dense layout.
- **X↔Z axis convention pinned** by `CodecAxisConvention.*`. The codec indexes `y*1024 + x*32 + z`, the pool `y*1024 + z*32 + x`; the round trip is lossless because the CA is symmetric under the swap, **which is why every other test is blind to it**.
- **`PacketDecodePlan`** — container index *i* is the *i*-th **set bit** of occupancy (a rank, not a slot number). §3.3.5's host packer was deliberately **not** built: a packet payload already *is* a codec batch container.
- **`VoxelEncoder` per-call stream** via `m_activeStream`.
- **Contract found:** the decoder never clears its destination. Air is absence, not a write.

---

## 3. Completed in shift 3 (IN THE WORKING TREE, NOT COMMITTED)

### 3a. `SVO_PAGE_COMPRESSED` — the fourth page-table state

`0xFFFFFFFC`, meaning *"real density exists but is not resident"*. Distinct from `EMPTY`,
and the distinction is load-bearing: `EMPTY` tells every later pass there was never
anything there, so nothing ever asks for it back.

**The dangerous part was not adding the state — it was the idiom already in the tree.**
Four sites spelled "this is a real page index" as
`state != EMPTY && state != SOLID && state != FALLBACK`. That is correct for exactly the
sentinels that existed when it was written, and a fourth falls straight through it, gets
multiplied by the page stride, and reads megabytes past the end of the pool. Nothing
faults — the pool is a big allocation — so the symptom is geometry from an unrelated
chunk, not a crash.

Fixed structurally, not site by site:

- New **`src/kernels/svo_page_state.cuh`** holds the sentinels and the only sanctioned
  predicates, `svoPageIsResident()` / `svoPageIsSentinel()` / `svoSentinelDensity()`.
  Sentinels are allocated **downward** from `0xFFFFFFFF`, so the test is one unsigned
  compare and a fifth state costs one line.
- **`render.cu` no longer carries its own copy of the constants** — it had duplicated them
  rather than including the sampler, which is precisely how a fourth state gets handled in
  one place and missed in another.
- Values pinned by matching literal `static_assert`s in *both* `svo_page_state.cuh` and
  `svoManager.h`. They cannot include each other (different compilers; the macro names
  collide with the namespaced constants), so drift now takes two deliberate edits.
- `SvoManager::markPageCompressed()` added — documented as *not* releasing the page index,
  because the encode that captures the page may still be reading it.

**One judgement call worth revisiting:** in `find_fallback_columns`, a `COMPRESSED` chunk
counts as *promoted* (the 3D mesher owns the column). Treating it as absent would hand the
column back to the heightmap and draw the 2.5D surface through the 3D geometry. This is
right, but it is the kind of decision that deserves a picture once the draw path is live.

### 3b. `DensityArena` — residency, pinning, dirty tracking, debounced encode

`src/compute/svo/densityArena.{h,cpp}`. **Device-free by design** — the CUDA half is a
single contiguous allocation the caller owns; `slotOffsetBytes()` is the only coupling.
Same discipline that lets three of the four packet suites run without a GPU.

- **Layout is the encoder's input format**: slots are 32768 B, contiguous, in slot order,
  so a run of slots feeds `encodeVolumetric()` with no gather and a decode targets them
  densely with no page-index array. Design §3.2 calls this free now, expensive later.
- **Dirty is `generation != encodedGeneration`**, the idiom `VoxelPacket` already uses. A
  bool cleared on completion gets one case wrong and it is the case that loses a brush
  stroke: an edit landing *while* the encode is in flight is captured by neither.
- **Pins are refcounted** — an edit and a bake can both hold one.
- **Debounce**: encode fires on `encodeDebounceTicks` (15 ≈ 250 ms) of no writes, or under
  pressure. Every write restarts it, so a 2-second drag costs **one** encode, not eight.
  **Pressure overrides the debounce; nothing overrides a pin.**
- **`maxEncodesPerTick = 1`** is not throughput tuning — `VoxelEncoder` has one bitstream
  buffer and one scratch set, so two concurrent encodes corrupt each other and surface as
  a decode failure in a *different chunk, minutes later* (design §R4).
- **`dirtyEvictionsRefused`** is counted, because a safety rule that never visibly fires is
  indistinguishable from one that is not there.

**20 device-free tests**, most of them about what the arena *refuses* to do. Two of them
were wrong on the first run and the arena was right — worth knowing, because both
mistakes were "I assumed a slot was protected when it was merely clean."

### 3c. Files touched this shift

```
src/kernels/svo_page_state.cuh          NEW — sentinels + the residency predicate
src/kernels/svo_sampler.cuh             includes it; one sentinel test, not three
src/kernels/render.cu                   dropped its duplicate constants; 4 sites fixed
src/kernels/mc.cu                       isUniformChunk now covers COMPRESSED
src/compute/svo/svoManager.{h,cpp}      COMPRESSED, predicates, asserts, markPageCompressed
src/compute/svo/densityArena.{h,cpp}    NEW — the arena's bookkeeping and policy
tests/suites/test_density_arena.cpp     NEW — 20 tests
cmake/ProjectSources.cmake              registers arena + its test
CMakeLists.txt                          NEW ctest entry: DensityArena
```

**Proposed commit message** (unconfirmed — `CLAUDE.md` requires developer sign-off):

```
feat(voxel): give density a transient arena and a state for being away
```

---

## 3b. Completed in shift 4 (IN THE WORKING TREE, NOT COMMITTED)

**The Zero-VRAM loop closes and is proven on a device.**

### `DensityPager` — the arena's device half

`src/compute/svo/densityPager.{h,cpp}`.

```
acquire -> decode bitstream into the slot's page -> page table = pageIndex
evict   -> encode the page into a bitstream      -> page table = COMPRESSED
```

- **Slots own pages for life.** One `reservePageIndex()` per slot at startup, never given
  back; chunks move *through* slots and the page table is re-pointed. This deletes the
  early-page-reuse hazard (§R3) by construction rather than re-implementing
  `VoxelStreamer`'s four-tick delay list.
- Two new `SvoManager` primitives: **`reservePageIndex()`** (a page bound to no chunk —
  `allocPage()` couples "give me a page" to "this chunk owns it", which is exactly the
  coupling an arena must break) and **`setPageIndexForChunk()`**, which *rejects sentinels*
  because a sentinel written as an index sends the sampler off to multiply `0xFFFFFFFC` by
  the page stride.
- **`IBitstreamStore`** is the seam; `HostBitstreamStore` is a knowingly-dumb placeholder
  (one `vector` per chunk — §3.1 says that is a non-starter at world scale). Swapping it
  for `WaterfallStreamer` is a contained change.
- **A lossy encode is refused, not stored.** Seed/payload/volume overflow leaves the chunk
  dirty rather than writing a bitstream that looks successful and quietly differs from what
  the user made.
- **`flushAllDirty()`** is what makes quitting safe. Deliberately *one pass* — "loop until
  clean" hangs forever on a chunk that cannot encode, and there is no concurrent writer.

**8 GPU tests**, headed by `DensitySurvivesBeingPagedOutAndBackIn`: stamp → encode → evict
→ assert the table says `COMPRESSED` → decode → **byte-identical**. With the bitstream as
the save format, anything less than exact is a corrupted save, not an artefact.

### `VoxelBakePipeline` wiring — opt-in, default off

`setDensityPager()`; null keeps today's behaviour exactly, which is why all 23 suites still
pass unchanged.

> **The residency set is not the halo, and they point opposite ways.**
> `expandHalo()` answers *whose mesh is now invalid* — N and its seven **negative**
> neighbours, because their cells sample forwards into N. Residency answers *whose density
> gets read* — N and its seven **positive** neighbours, because meshing N samples
> `gx..gx+1`. Using the halo for residency leaves every job's far faces reading a compressed
> neighbour as air, closing the surface off along exactly the boundaries just edited.

A job of *k* chunks therefore needs up to **8k** slots; `initialize()` warns when the arena
is smaller, because the failure mode is silent (acquires refuse, chunks return to the dirty
set, bakes just never happen). Pins are released on every exit path — publish, supersede,
dispatch failure and dropped job — since a leaked pin strands a slot permanently.

### ⚠️ Two things to fix before the pager is switched on for real

1. **`DensityPager::update()` blocks the calling thread.** `VoxelEncoder::getCompressedSizeBytes()`
   and `copyBitstreamToHost()` both `cuStreamSynchronize`, so every encode drains the bake
   stream from the CPU. That breaks the "never synchronise on the editor thread" discipline
   the whole pipeline is built on. Design §2.4 already lists the fix — a pipelined size
   readback — and it should land *before* this path is enabled by default.
2. **The bake wiring has no test with a pager attached.** The pager has 8 GPU tests and the
   bake path is compile-verified and default-off, but nothing exercises the two together.
   `VoxelBakePipelineTest`'s fixture pre-allocates every page via `allocPage()`, so a
   pager-attached variant needs an arena-sized pool and bitstream-sourced density — a
   different fixture, not a new case. **This is the first job of shift 5.**

### Files touched this shift

```
src/compute/svo/densityPager.{h,cpp}     NEW — decode/encode, page-table flipping
src/compute/svo/svoManager.{h,cpp}       reservePageIndex, setPageIndexForChunk
src/compute/svo/voxelBakePipeline.{h,cpp} optional pager, residency set, pin release
tests/suites/test_density_pager.cpp      NEW — 8 GPU tests
cmake/ProjectSources.cmake, CMakeLists.txt  registrations + DensityPager ctest entry
```

**Proposed commit message** (unconfirmed — `CLAUDE.md` requires developer sign-off):

```
feat(voxel): page density in and out through the arena
```

---

## 3c. Completed in shift 5 (IN THE WORKING TREE, NOT COMMITTED)

**Both of shift 4's blockers are resolved.** Phase 1's remaining work is now the Cubes
representation and the switch-on, nothing else.

### The paged bake fixture — the coverage gap is closed

`VoxelBakePagedTest` in `test_mesh_cache.cpp`: the *same* pipeline, against a pool that
**cannot hold the world** — **24 arena slots for 64 chunks**, the other 40 living only as
bitstreams and marked `SVO_PAGE_COMPRESSED`.

Four tests, and the headline one asserts that a bake driven entirely off compressed density
produces **the same vertex count the mesher produces for that chunk**. That is the claim
the whole arena rests on. The others cover: every chunk is authored despite the pool being
3× too small; a job the arena refuses is *deferred, never dropped*; and the idle pipeline
holds **no pins** — a leaked pin is a slot the arena can never reuse, and the symptom is
bakes that stop happening some minutes later.

`maxChunksPerJob = 2` because a *k*-chunk job reads up to *8k* chunks. **LOD0 only**,
deliberately: nothing regenerates the mips of a decoded page yet, so baking LOD1/LOD2 here
would assert against pools the fixture knowingly leaves stale — testing the gap rather than
the pipeline.

### The encode no longer blocks the caller

`VoxelEncoder` gained three **pipelined readbacks** that never synchronise, and
`DensityPager` drives them as an event-polled state machine:

```
Idle -> ReadingHeader  : kernels + header/counter copies issued, event recorded
     -> ReadingPayload : size now known, payload copy issued
     -> Idle           : bytes in the store, arena told
```

The payload's **size is itself a device-side result**, which is why the readback cannot be
one hop — the header has to land before anyone knows how many bytes to ask for. Each arrow
is taken only on a successful `cuEventQuery`, so an encode costs **two extra ticks of
latency and zero CPU stall**. Encodes are background work; latency is free there and a
stall is not.

Destinations are **pinned** (`cuMemAllocHost`) — a device-to-host copy into pageable memory
is staged through a driver bounce buffer and is not truly async, which would quietly put
back the stall this removes.

**Asserted from the side**, because "did it complete" and "did it complete without waiting"
are different claims and only the second is hard: `UpdateStartsAnEncodeWithoutWaitingForIt`
checks the encode is **still in flight when `update()` returns**. The failure this guards
against is invisible — a `cuStreamSynchronize` there yields correct results, correct stats,
and a frame-time regression no test fails on. `OnlyOneEncodeIsEverInFlight` pins §R4.

`flushAllDirty()` **is** still allowed to block, and now says so explicitly: it is a save or
a teardown, not a tick, and quitting with density only in the arena loses it outright.

### Files touched this shift

```
src/compute/cuda/voxelEncoder.{h,cpp}    3 pipelined readbacks; blocking ones kept for tests
src/compute/svo/densityPager.{h,cpp}     event-polled encode state machine, pinned staging
tests/suites/test_density_pager.cpp      pumpEncodes(); +2 tests (non-blocking, single-flight)
tests/suites/test_mesh_cache.cpp         NEW VoxelBakePagedTest fixture + 4 tests
CMakeLists.txt                           NEW ctest entry: VoxelBakePaged
```

**Proposed commit message** (unconfirmed — `CLAUDE.md` requires developer sign-off):

```
feat(voxel): pipeline the encode readback and bake from compressed density
```

---

## 4a. Shifts 7–9 — THE CUBES REFACTOR, AS BUILT

§4 below is the shift-6 *plan*. It is kept because its reasoning still holds, but three of
its assumptions were wrong and the corrections are the useful part of this section.

### Committed

| Commit | What |
|---|---|
| `e246028` | Shell pool in `VoxelMeshCache`, cubes stage in the bake, 3 verification tests, cache instantiated in the app behind `r_voxelCachedGeometry` |
| `ee7cb20` | Per-edit invalidation, `ExecuteIndirect` draw path, cvar defaulted on |
| `7975cab` | Crash fix: `mark_shell_voxels_kernel` indexing a page that does not exist |
| `59e371d` | Geometry Cache debug panel + live A/B toggle |
| `fd8a583` | `regenerateMips()` after a decode — the coarse-LOD gap, closed |
| `7e80692` | The per-frame Cubes extraction deleted, both halves (−380 lines) |

### What §4's plan got wrong

1. **"Delete the per-frame graph" is only half the Cubes path.** `buildScanGraph(2)` is
   hardcoded; LOD0 and LOD1 go through `extract_shell_voxels_lod_kernel`
   (`voxelRenderManager.cpp` ~493). Both read the pool every frame and both must go.
2. **`VoxelMeshCache` and `VoxelBakePipeline` had never been instantiated outside the
   tests.** Step 2c presupposed an app-side cache that did not exist; wiring it was most of
   shift 7's second half.
3. **`mark_shell_voxels_kernel` requires `blockDim == lodDim`.** It assigns one thread per
   column and does not stride. The old graph only ever ran it at LOD2 (8×8), where the
   meshing block size of 16 was accidentally sufficient. At LOD0 with 16 it marks a quarter
   of each chunk. **Caught by the verification test on its first run** — this is the whole
   argument for having written that test first.

### Two more hazards found by building it

- **Shell marking reads *negative* face neighbours** (`gx-1`, `gy-1`, `gz-1`), which the
  residency set never pinned. Under the pager a compressed neighbour answers "air", so every
  boundary voxel looks exposed and the chunk grows a wall of cubes along its lower faces.
  Residency is now 11 chunks per chunk: the 8 forward ones the mesh reads plus the 3 backward
  **face** neighbours. Not the diagonals — the marking never samples those.
- **The kernels assume every chunk in a job has a page.** The bake feeds them the job's
  chunks directly, and a job legitimately contains chunks with no density. The editor's world
  comes up EMPTY, so priming queued the whole grid and it faulted on the first tick. Fixed in
  the kernel (residency test) *and* in priming (scan the host page table, queue only chunks
  with density, keyed on `getTableVersion()` so streamed-in and voxelised chunks are caught —
  the edit callback only announces what `RockModifierSystem` rewrote).

### Shift 11 — the pager's edit path is safe; the store is not yet real

| Commit | What |
|---|---|
| `0d49ce3` | `ResidencyMode::Forced` — encode-then-evict for the edit path, +2 tests |
| `35769a7` | `materialise()` routed through the pager, `markWritten()`, pin scope guard, +3 tests |

**Forced residency forces the ENCODE, never the eviction.** A dirty slot holds the only copy
of somebody's density and a pinned one is being read right now; neither is ever taken by force.
`flushDirtyForSpace()` drives dirty slots through the encoder synchronously and asks again —
the accepted micro-stutter, nothing lost. It stops at the *first* slot it frees, which is what
separates it from `flushAllDirty()`.

**Three things found by building it, all of which will bite the next person:**

1. **`SvoManager::getPage()` is an incomplete view of residency under the pager.** There are two
   parallel structures: `allocPage()` inserts into the page **map** that `getPage()` reads,
   while the pager only ever re-points the page **table**. Anything resolving residency through
   `getPage()` reads *air* for a paged world regardless of what is in the pool. This cost most
   of a debugging session — two wrong hypotheses about the write path before the read path was
   suspected. `PagedEditTest::pagedDensityAt()` shows the correct form.
2. **A single edit still cannot exceed `slotCount`.** Forced eviction cannot help, because the
   chunks it would evict are the ones *this* edit already pinned. Either the arena is sized
   ≥ the largest possible brush footprint (a constraint to assert at startup), or
   `rebuildAndRestamp` learns to stamp in batches of `slotCount` with an encode between them.
   **Not yet decided, and not yet enforced** — today the surplus chunks are dropped with a
   `LOG_ERROR`.
3. **`releaseEmptiedChunks` must not run under the pager.** `freePage()` would hand back a page
   an arena slot owns for life. Currently harmless only because `freePage` resolves through the
   page map the pager never populates — an accident, not a property.

### ⚠️ ITEM 4 IS BLOCKED BY A UNIT MISMATCH, NOT BY EFFORT

Hooking the pager's store into the waterfall **cannot be done as an `IBitstreamStore` adapter**,
and this should be settled before anyone starts writing one:

* The pager encodes **one chunk at a time** into a single-chunk container (`maxEncodesPerTick`
  is 1 because `VoxelEncoder` is not reentrant — R4).
* The waterfall stores and moves **packets**: 4×4×4 = 64 chunks in *one* container. Its whole
  value is packet-granular I/O.

A per-chunk store cannot be expressed in a per-packet pipeline without either one packet per
chunk — wasting 63/64 of every packet and defeating the point of the tier — or the per-packet
encode redesign `densityPager.h` already describes: the arena must hold a whole packet at once
and the debounce must become per-packet. **That is the real shape of item 4**, and it is a
design change rather than an adapter.

Until it is done, `HostBitstreamStore` is still the store, so **turning the pager on trades VRAM
for unbounded host RAM**. That is why item 1 (instantiating the pager in the app) is also not
done: it is gated on having a store worth shipping, not on the wiring.

### ⚠️ WHAT STANDS BETWEEN HERE AND THE 1.14 GiB

The per-frame extraction is now deleted (`7e80692`). What remains is **not a flag flip**, and
shift 10 established why by looking rather than assuming:

**`DensityPager` is not instantiated anywhere in `src/`.** `setDensityPager()` is never called.
This is the same shape as the `VoxelMeshCache` discovery in shift 7 — the mechanism is built
and tested, and has never run in the application. Turning it on means:

1. **An owner and a lifetime for the pager**, as `VoxelRenderManager` now has for the cache,
   plus the `setDensityPager()` call into `VoxelBakePipeline`.
2. **Route `RockModifierSystem`'s writes through it** — `makeResident()` → `pin()` → stamp →
   **`markWritten()`** → `unpin()`. Migration step 3, and the one that is not housekeeping: a
   density write the arena does not know about is dropped on eviction, and per §0.1 the
   bitstream is the save format, so that is **user work destroyed silently**.
   - `materialise()` currently calls `SvoManager::allocPage()` directly. With the arena owning
     slots for life that is a second allocator over one pool, so this is a rewrite of
     `materialise()`, not an added call.
   - **Open design question:** an edit is synchronous and all-or-nothing, but the arena is
     bounded. A brush whose footprint exceeds `slotCount` cannot be made fully resident. The
     current code drops chunks it cannot materialise with a warning; under the pager that
     stops being an exceptional path. Decide this before writing the code.
3. **`HostBitstreamStore` must go first, or the reclaim is a lie.** It is one
   `std::vector<uint8_t>` per chunk in a hash map — §3.1's "non-starter at world scale". With
   it behind `IBitstreamStore`, every evicted chunk's bitstream moves to an unbounded host
   heap: VRAM traded for RAM, not saved. `WaterfallStreamer` is what belongs there, and
   `IBitstreamStore` is the seam it goes through.

Only then: `SvoManager` initialised with `slotCount` pages instead of `maxPages`.

### The coarse-LOD blocker is gone

Was item 1 of this list at end of shift 9; closed in `fd8a583`. See below.

### The coarse-LOD gap is closed

`regenerateMips()` runs inside `DensityPager::decodeInto()` now, on the caller's stream. It
was documented as the caller's job because the mip kernel lives in `RockModifierSystem`; that
was true of the kernel and false of the work, and none of that class is needed to launch it.
`CoarseLodsAreRebuiltWhenAChunkIsPagedBackIn` covers it and **is verified in both directions**
(561 LOD1 mismatches with the call removed).

### A note on the tests, worth keeping

Two of this refactor's tests were initially green for the wrong reason, and both times the
*reference* was the problem rather than the assertion:

- Every bake fixture allocates a page for every chunk, so the bake had **never** been handed a
  chunk without one. That is why the startup crash reached the editor.
- The mip test's first reference read LOD1 before eviction — which is zeros, because the
  pager fixture's `stamp()` writes LOD0 only. It would have passed against a build that never
  generated mips at all.

**Check what a new test compares against, not just what it asserts.**

And a third instance of the same lesson, from shift 10: deleting
`extract_shell_voxels_lod_kernel` broke both Cubes verification tests at once. It is their
**oracle** — the cached path reuses mark/scan/pack, so a test written against those compares
an implementation with itself. The kernel is therefore kept despite nothing in the engine
calling it, and its header says so. Do not finish the job.

### ⚠️ Do not delete the Geometry Cache panel's default-on

`EditorUI::showGeometryCache` defaults true and carries the `r_voxelCachedGeometry` checkbox.
That checkbox is now the ONLY way to compare the cached representation against anything at
runtime, because the per-frame path it used to toggle to is gone — the toggle now selects
"cubes or no cubes". Its value is diagnostic rather than comparative from here on; the real
comparison lives in the two headless tests above.

---

## 4. Where shift 7 picks up — THE CUBES REFACTOR (the shift-6 plan; see §4a)

**Start a fresh shift for this.** Shift 6 surveyed it, got the developer's decision (below)
and stopped without cutting into it, because the change is only correct in one piece and a
half-finished draw path is the one state nothing else can proceed from.

### ⚠️ Decision already taken — do not re-ask

Shift 6 raised that caching Cubes forces the **step 2c draw rewire**, whose correctness is
"does the picture look right" and which no test in this repo can answer. The design
deliberately sequenced 2c last for exactly that reason:

> Wiring it in the same pass as the pieces underneath it would mean a visual bug and a
> logic bug arriving together with no way to tell them apart. — design.md §5

**The developer chose to proceed anyway, with the whole refactor in one pass, accepting
that the draw path lands unverified.** That is a legitimate call — the alternative stalls
Phase 1 indefinitely — but it changes what "done" means here: **tests passing will NOT mean
this works.** Nothing in the suite renders. Budget real time for a visual pass afterwards,
and expect any regression to look like missing or duplicated geometry that is not
attributable to a single change.

### The change, in dependency order

1. **A `ShellInstance` cache pool.** `MeshBlockAllocator` counts *elements*, not bytes, so
   it is reusable as-is with an 8-byte element. Its own pool, not the vertex one — different
   element size. A `ShellInstance` is 8 bytes against a 60-byte vertex, so caching one per
   loaded chunk is cheap; §R2 says this can be afforded for *every* loaded chunk.
2. **A cubes stage in `VoxelBakePipeline`.** Extract the chunk's shell instances while its
   density page is still resident — mark → scan → pack for **one chunk**, using the existing
   `render.ptx` kernels — and publish the block alongside the three mesh LODs. This is §R2's
   actual resolution: stop treating Cubes as a second pipeline and make it *a fourth thing
   the bake produces*.
3. **Per-chunk `ExecuteIndirect` (step 2c).** `IndirectVoxelPass` currently issues one draw
   over a packed per-frame list; it becomes one `ExecuteIndirect` per LOD over the record
   table, because each LOD needs its own `getWorldMatrix(lod)`. `cmdSigDrawInstanced` already
   exists and `cache.buildDrawLists()` already produces the items — design.md §5 has the
   loop written out.
4. **Delete the per-frame graph.** `voxelRenderManager.cpp` ~line 1000: memset →
   `find_active_chunks` → `mark_shell_voxels` → scan → `pack_shell_voxels`, plus
   `m_scanGraph`/`m_scanGraphExec`/`m_findChunksNode` and the double-buffered
   `m_dShellInstances`. §R2 notes this graph is the most expensive thing in the Cubes path,
   so it going away is a win in its own right. `clearInactiveRepresentation()` goes too —
   with one allocator and one publication protocol there is no second representation to
   clear.
5. **Enable and shrink.** Pager attached by default; `SvoManager` initialised with
   `slotCount` pages instead of `maxPages`. **This is the payoff and none of it has been
   collected yet** — every shift so far has built mechanism.

### The one thing that *is* headless-provable, and is worth doing first

Before the draw rewire, assert the **cached** shell instances for a chunk match what the
**current per-frame graph** produces for that same chunk. That test is cheap, it is the only
part of this refactor a machine can check, and it is what makes the eventual switch
attributable: if the picture is wrong afterwards and this test passes, the bug is in the
draw path and nowhere else.

### Also still outstanding from earlier shifts

3. **Route `RockModifierSystem`'s writes through the pager**: `makeResident()` → `pin()` →
   stamp → `markWritten()` → `unpin()`. This is where §3.4's hot-chunk pinning pays off, and
   it is what makes a gizmo drag cost one encode instead of 120. **`markWritten()` is not
   optional** — a density write the arena does not know about is dropped on eviction.
4. **Then** the packet-granularity encode described under the gaps below.

### Phases 2–6 — not started, and one decision already made

Nothing on the roadmap past Phase 1 has been touched. One design answer is already given
and should be honoured rather than re-litigated:

> **Phase 6 (live per-LOD budgets): resize by re-allocating.** The developer confirmed that
> changing a cache budget on the fly should allocate a new VRAM pool, destroy the old one,
> and let the streamer re-populate naturally. **No data migration between pools.** For a
> transient cache that is the safest and most robust option, and it avoids an online
> compactor's worth of complexity for a control the user touches rarely.

### Known gaps deliberately left

- **Encodes are one chunk at a time**, so each pays 36 bytes of container overhead for
  ~2.7 KiB of payload — and `packetSpace.h` opens by explaining that per-chunk encoding is
  close to the worst thing you can do with this codec. It is correct and temporary. The
  right granularity is the **packet** (64 chunks, one container), which is what the
  waterfall already stores and moves; getting there needs the arena to hold a whole packet
  at once and the debounce to be per-packet. That is a design change, not tuning.
- **`HostBitstreamStore` is a placeholder** — one allocation per chunk, which §3.1 says
  does not scale. `IBitstreamStore` is the seam to `WaterfallStreamer`.
- **LOD1/LOD2 are not regenerated after a decode.** The decoder reconstructs 32³ only, so a
  decoded chunk is correct at LOD0 and stale at the coarser levels until `regenerateMips()`
  runs on it. The mip kernel lives in `RockModifierSystem`, which is why this waits for
  step 3.
- **`VoxelStreamer::fenceAgainst()` is not called** by the pager. It matters once the
  streamer and the pager can write the same pages, which is step 3 (design §R5).
- **Nothing outside the pager sets `SVO_PAGE_COMPRESSED`.** With the pager unattached — the
  default — the state is inert and the density path is byte-for-byte what it was.

---

## 5. Environment notes

- **Builds need vcvars.** The shell has no MSVC environment. Write a `.bat` calling VS
  **18** Community's `vcvars64.bat` and run that — inline `cmd /c "...vcvars64.bat" && cmake`
  from Git Bash gets its quoting mangled.
- **`ctest` alone does not reconfigure.** A new `add_test` is invisible until a build has
  run. Build, *then* test, or the new entry silently does not run.
- **Validate against Release, not Debug** — `-G` in Debug PTX blows the register budget.
- A **CMake deprecation warning** from the vendored `d3d12memoryallocator` appears on
  reconfigure. Pre-existing, not a compiler warning, not ours.
- Presets: `ctest --preset correctness` (excludes `*Benchmark*`), `--preset benchmarks`.

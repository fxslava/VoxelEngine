# Session Handoff — Voxel Engine Roadmap

**Last updated:** 2026-08-15, end of shift 4
**Branch:** `develop` · **Last commit:** `8ac1e45` (shift 3)
**Build:** clean, zero `/W4` warnings · **Tests:** 23/23 ctest entries pass
**Uncommitted:** yes — shift 4's work is in the working tree, see §3b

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

---

## 1. Status

| # | Phase | Status |
|---|---|---|
| 1 | Zero-VRAM freeze & on-the-fly decoding | **Mechanism complete and proven end to end** (§3b). Off by default; §4 is what turning it on needs |
| 2 | Frustum culling for procedural primitives | Not started |
| 3 | Hybrid mesher (heightmap + voxels) | Not started |
| 4 | Data-driven live icons & UI scaling | Not started |
| 5 | "WizTree-style" geometry cache profiler | Not started |
| 6 | Per-LOD geometry cache configuration | Not started |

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

## 4. Where shift 5 picks up

The mechanism is built and proven; what is left is **turning it on safely**. In order:

1. **A bake-pipeline test with a pager attached.** The one real coverage gap (§3b). Needs a
   fixture whose pool is arena-sized and whose density comes from bitstreams rather than
   `allocPage()` per chunk. Do this first — everything below changes behaviour, and this is
   what will catch it.
2. **Pipelined encode-size readback** so `DensityPager::update()` stops draining the stream
   (design §2.4). Until this lands, enabling the pager trades 1.14 GiB of VRAM for a CPU
   stall on every encode, which is not a trade worth shipping.
3. **Route `RockModifierSystem`'s writes through the pager**: `makeResident()` → `pin()` →
   stamp → `markWritten()` → `unpin()`. This is where §3.4's hot-chunk pinning pays off, and
   it is what makes a gizmo drag cost one encode instead of 120. **`markWritten()` is not
   optional** — a density write the arena does not know about is dropped on eviction.
4. **Cached Cubes representation (design §R2).** `render.cu`'s `find_active_chunks` already
   excludes `COMPRESSED` from the active list — correct, but it means Cubes mode draws
   nothing for a compressed chunk until its `ShellInstance` list is cached like a LOD.
   **This gates switching the pager on by default.**
5. **Shrink the pool.** Once 1–4 hold, `SvoManager` is initialised with `slotCount` pages
   instead of `maxPages` and the 1.14 GiB is actually returned. Everything before this is
   mechanism; this is the payoff.
6. **Then** the packet-granularity encode below.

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

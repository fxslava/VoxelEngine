# Session Handoff — Voxel Engine Roadmap

**Last updated:** 2026-08-15, end of shift 3
**Branch:** `develop` · **Last commit:** `e52ab5e` (shift 2)
**Build:** clean, zero `/W4` warnings · **Tests:** 22/22 ctest entries pass
**Uncommitted:** yes — shift 3's work is in the working tree, see §3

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
| 1 | Zero-VRAM freeze & on-the-fly decoding | **Foundations + arena done.** Bake-pipeline integration **not started** (§4) |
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

## 4. Where shift 4 picks up

The remaining Phase 1 work is **one indivisible integration**. Suggested order *within* it:

1. **Allocate the arena on the device** and give `SvoManager` a mode where the LOD0 pool
   *is* the arena (`slotCount` pages, not `maxPages`). Keep the page table as the
   addressing mechanism — every kernel resolves density through `getVoxelDensityLOD()` and
   that must not change.
2. **Route `RockModifierSystem`'s writes through the arena**: `acquire()` → pin → stamp →
   `markWritten()` → unpin. This is where §3.4's hot-chunk pinning actually pays off.
3. **Add decode + encode stages to `VoxelBakePipeline`.** It already owns streams, events
   and the generation/coalescing protocol. The decode goes *before* the estimate; the
   encode is driven from `collectEncodeCandidates()`. Must call
   `VoxelStreamer::fenceAgainst()` (design §R5).
4. **Cached Cubes representation (design §R2)** — has to land in the *same* change, or
   Cubes mode silently draws air for every compressed chunk. `render.cu`'s
   `find_active_chunks` already excludes `COMPRESSED` from the active list, which is
   correct but means the cubes have to come from somewhere else.
5. **Then** flip chunks to `SVO_PAGE_COMPRESSED` on arena eviction.

**Do not start this without room to finish it.** Steps 1–5 are only correct together.

### Known gaps deliberately left

- **Nothing sets `SVO_PAGE_COMPRESSED` yet.** The state, the predicates and every kernel's
  handling of it are in and tested; no code path produces it. That is intentional — it
  means the sentinel work is inert until step 5 above, so it cannot break the density path
  in the meantime.
- **The arena has no device allocation.** By design (§3b); step 1 adds it.
- **`assets/scenes/rock_smoke.scene`** has been modified in the working tree since before
  shift 2 — not by any shift. Probably an editor run. Left alone.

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

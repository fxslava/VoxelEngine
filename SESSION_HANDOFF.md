# Session Handoff — Voxel Engine Roadmap

**Last updated:** 2026-08-14, end of shift 2
**Branch:** `develop`
**Baseline at shift start:** `146ba37` (clean tree)
**Build:** clean, zero `/W4` warnings · **Tests:** 21/21 ctest entries pass

---

## 0. Read this first — the state this shift actually inherited

**There was no `SESSION_HANDOFF.md` and the working tree was clean.** No stash, no
untracked files, no uncommitted changes. Whatever shift 1 did left nothing behind beyond
what is already in `146ba37`, so the "Phase 1 groundwork in progress" in the shift-2 brief
did not correspond to anything on disk. Shift 2 therefore started Phase 1 from the
committed baseline rather than resuming a partial change.

**The roadmap's vocabulary does not match the codebase.** Worth knowing before searching
for things that are not there:

| Roadmap term | What it actually is |
|---|---|
| `VoxelMesher` | does not exist. Meshing is `MeshBuilder` + `VoxelBakePipeline` + `mc.cu` |
| "Density View" | does not exist as a type. The concept maps to the density arena in `virtualVoxelPaging/design.md` §3.2 |
| "Flood-Fill seed support" | **already implemented** — Phase B volumetric flood, landed in `c972461`, decoder side at `voxel_encoder.cu:1288` |

The authoritative plan is **`docs/virtualVoxelPaging/design.md`** (with
`docs/packetStreaming/design.md` for the tiers). The roadmap's 6 phases are a different
slicing of the same work; where they disagree, the design docs are the ones with measured
numbers behind them.

---

## 1. Status

| # | Phase | Status |
|---|---|---|
| 1 | Zero-VRAM freeze & on-the-fly decoding | **Foundations done** (§2). Integration **not started** (§3) |
| 2 | Frustum culling for procedural primitives | Not started |
| 3 | Hybrid mesher (heightmap + voxels) | Not started |
| 4 | Data-driven live icons & UI scaling | Not started |
| 5 | "WizTree-style" geometry cache profiler | Not started |
| 6 | Per-LOD geometry cache configuration | Not started |

**Scope note, stated plainly so the next shift can plan against it rather than discover it:**
Phase 1 alone is step 4 + step 5b of the paging design — a density arena, a fourth page-table
state, encoder reentrancy, hot-chunk pinning and debounced encode, touching `SvoManager`,
`RockModifierSystem` and `VoxelBakePipeline`. It is not a one-shift task, and Phases 2–6 are
each substantial on top of it. This shift deliberately took the decode path's *foundations*
to a complete, tested, self-consistent state rather than leaving a half-migrated arena
behind, which would have been the worst possible thing to hand over.

---

## 2. What shift 2 completed

All five pieces are the concrete blockers `virtualVoxelPaging/design.md` §3.3 and §2.4 name.
Every one is covered by a test that fails if it regresses.

### 2a. `VoxelDecoder` takes a per-call stream (§3.3.2)
`decodeBatchAsync(bitstream, out, count, pageIndices = 0, stream = nullptr)`. Omitting the
stream keeps the old behaviour, so no existing caller changed.

### 2b. The decoder kernel scatters through page indices (§3.3.1)
`mega_cellular_decoder_kernel_256` grew a trailing `const unsigned int* page_indices`.
**Null keeps the dense layout** (chunk *i* at `i * 32768`), which is what the encoder
round trip, the benchmarks and the future arena all want. Non-null writes chunk *i* to page
`page_indices[i]`, so a decode can land straight in the SVO page pool with no gather pass.

`chunk_base_1d` is now `size_t`, which also removes a latent `int` overflow past 65,536
chunks that the old `chunkIdx * 32768` had.

### 2c. The X↔Z axis convention is pinned, not just noted (§3.3.3)
The codec indexes `y*1024 + x*32 + z`; the page pool indexes `y*1024 + z*32 + x`. The round
trip is lossless because the CA's 6-neighbourhood is symmetric under that relabelling —
**which is exactly why every existing round-trip test is blind to it.**

`CodecAxisConvention.SeedIndicesAreCodecOrderNotPoolOrder` writes one isolated voxel at a
known pool index, reads the seed the encoder emits, and asserts that the codec's X is the
pool's Z and vice versa. Long comments at both the kernel and `VoxelDecoder` now say so.

### 2d. `PacketDecodePlan` — the joint between the tiers and the codec
`src/compute/streaming/packetDecodePlan.{h,cpp}`, device-free.

> **The design doc's §3.3.5 host packer was NOT built, on purpose.** It was specified against
> the per-chunk storage model of §3.1, which the packet model superseded (§5). A packet's
> payload already *is* a codec batch container, byte for byte — `PacketBlobHeader`'s comment
> says so and `encodePacketBlob()` makes it true. **There is nothing to synthesise.** What
> was actually missing is the part that was never the packer's job: deciding which page each
> of the container's chunks goes to.

The correctness argument, which is the whole file:

> Container index *i* is the ***i*-th set bit** of the occupancy word — a **rank**, not a slot
> number. The two coincide when occupancy is a prefix mask, which is the common case and
> therefore the case that hides the bug. **The tests use sparse occupancy deliberately.**

Also validates the container before the device sees it (tag, count vs. `popcount(occupancy)`,
TOC offsets in range), with distinguished failure reasons — `UnresolvedPage` is the only one
worth retrying.

### 2e. `VoxelEncoder` takes a per-call stream (§2.4)
`encodeVolumetric(..., stream = nullptr)` plus an `activeStream()` accessor. Implemented as
an `m_activeStream` field rather than an argument threaded through eight private helpers,
which is safe **only because the encoder is explicitly non-reentrant** (design §R4: one
`d_bitstreamBuffer`, one scratch set). That reasoning is written into the field's comment so
it is not re-derived or quietly invalidated. `destroy()` now also clears `m_cuda`.

### A contract this work discovered

**The decoder does not clear its destination.** It writes only the voxels it reconstructs;
air is *absence*, not a write. Decoding into a page holding anything but zeros leaves that
page's air voxels carrying the old contents — correct where solid, stale everywhere else,
which reads as a codec bug and is not one.

Found by poisoning the destination pages with `0xCD` in the scatter test. `SvoManager`'s
allocator already zeroes pages, so the arena path gets this free; anything decoding into a
page it did not just allocate must clear it first. Documented on `VoxelDecoder` and pinned by
`DecoderScatter.ChunksLandInTheirPagesAndNowhereElse`.

### Files touched

```
src/kernels/voxel_encoder.cu                     decoder kernel: page indirection + axis comment
src/compute/cuda/voxelDecoder.{h,cpp}            stream + page indices + the two contracts
src/compute/cuda/voxelEncoder.{h,cpp}            per-call stream via m_activeStream
src/compute/streaming/packetDecodePlan.{h,cpp}   NEW — container/page joint
cmake/ProjectSources.cmake                       registers packetDecodePlan
CMakeLists.txt                                   NEW ctest: CodecDensitySource; PacketSpace extended
tests/suites/test_volumetric_prep.cpp            +4 tests (axis, scatter, dense, job stream)
tests/suites/test_packet_space.cpp               +5 tests (decode plan, device-free)
```

**Nothing is committed.** The tree carries all of the above as working changes; `CLAUDE.md`
requires the commit message to be confirmed with the developer first.

---

## 3. Where the next shift picks up

Phase 1's remaining work, in dependency order. This is step 4 + the rest of 5b.

1. **The density arena** (§3.2). `SvoManager`'s pool stops being world storage. Lay it out
   as `maxJobChunks × 32768` contiguous bytes so `encodeVolumetric()` consumes it directly
   with no gather — **free if designed in now, expensive to retrofit.** The decoder can
   already target it: dense layout, no page indices needed.
2. **`SVO_PAGE_COMPRESSED = 0xFFFFFFFC`** as a fourth page-table state. Audit surface is
   small — density is read only in `mc.cu` and `render.cu` — but see §R2: Cubes mode has to
   become a cached representation in the same change or it silently draws air.
3. **Wire the decode into `VoxelBakePipeline`.** It already owns streams, events and the
   generation/coalescing protocol; the decode is a new stage before the estimate. Must call
   `VoxelStreamer::fenceAgainst()` (§R5).
4. **Hot-chunk pinning + debounced encode** (§3.4). Without these a gizmo drag pays the
   encode — the most expensive stage — 120 times instead of once.
5. **Encoder reentrancy** (§R4): serialise, or pool two instances.

**The recovery path is why this can be brought up incrementally:** `RockModifierSystem` can
regenerate any chunk from the placement registry and the canvas, so a missing or stale
bitstream is *never fatal*. The codec can be enabled per-chunk behind a flag rather than
becoming a new single point of failure on day one.

**Still open, and it changes Phase 3 more than anything else** (design §6.3): is the CSG
registry the authority indefinitely, or is a freeform 3D sculpt brush planned? The moment
one exists, the bitstream *becomes* the save format and L2 eviction may no longer discard
data. Worth asking the developer before the arena's eviction policy is written.

---

## 4. Environment notes

- **Builds need vcvars.** The shell has no MSVC environment; `cmake --build` fails with
  missing `<cstdint>`. Write a `.bat` that calls VS **18** Community's `vcvars64.bat` and run
  that — inline `cmd /c "...vcvars64.bat" && cmake` from Git Bash gets its quoting mangled.
- **`ctest` alone does not reconfigure.** A new `add_test` in `CMakeLists.txt` will not appear
  until a build has run. Build, *then* test, or the new entry is silently missing.
- **Validate against Release, not Debug.** `-G` in Debug PTX blows the register budget and
  CUDA tests fail there by design.
- Test presets: `ctest --preset correctness` (excludes `*Benchmark*`), `--preset benchmarks`.

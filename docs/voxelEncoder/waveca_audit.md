# WaveCA Codec — Architectural Audit

**Scope:** boundary-based CA voxel encoder/decoder, ahead of the Volumetric Flood-Fill (Volume Seeds) upgrade.
**Revision audited:** branch `develop` @ `35c0691`
**Date:** 2026-08-13
**Status:** prerequisites 1–4 of §3.6 implemented; volumetric CCL and Phase B decoder not started.
See [§3.6](#36-sequencing) for what has landed.

> **Correction (post-implementation).** The fully-solid figure originally given as 65 558 B omitted the
> stream header. With the 16-byte header of the day the measured value was **65 574 B**, exercised by
> `VolumetricTopology.SolidChunkIsAllInteriorExceptItsFaces`. The ratio (0.50×) and every conclusion drawn
> from it are unchanged. The shell-only target is correspondingly 11 578 B rather than ≈11 560 B.
>
> **Second correction (`d04448a` audit).** `VoxelBitstreamHeader` is now **24 bytes**, not 16 —
> `occupancyLo` / `occupancyHi` were added so a container can say which of its 64 slots it holds
> (`static_assert(sizeof(VoxelBitstreamHeader) == 24)`). Every figure in this document that
> includes the header is therefore 8 bytes low; the solid-chunk figure is **65 582 B**. The ratios
> move in the fourth decimal place and no conclusion changes.
> `tests/suites/test_volumetric_prep.cpp:494` still prints `65574` as its hardcoded baseline —
> a display constant, not an assertion, and the one place the old number is still emitted.

---

## Contents

- [00 — Orientation: what the codec actually is](#00--orientation-what-the-codec-actually-is)
- [01 — Phase 1: codec tracing & execution flow](#01--phase-1-codec-tracing--execution-flow)
- [02 — Phase 2: bitstream & memory layout](#02--phase-2-bitstream--memory-layout)
- [03 — Phase 3: volumetric integration strategy](#03--phase-3-volumetric-integration-strategy)

---

## 00 — Orientation: what the codec actually is

WaveCA is a **surface codec, not a volume codec**. It encodes a 32³ chunk as a set of seed voxels plus a
breadth-first traversal record: every solid voxel the wavefront visits emits exactly one payload entry of
*1 byte of child-pointer mask + 1 byte of density*. Air costs nothing.

That gives a clean cost model, and it is the whole reason the volumetric upgrade is needed:

| Metric | Value |
| --- | --- |
| Cost per solid voxel | 2 B |
| Cost per air voxel | 0 B |
| Break-even fill ratio | 50 % |
| Solid chunk "compression ratio" | **0.50×** (i.e. 2× expansion) |

Above 50 % fill the codec **expands** the data. A fully solid 32³ chunk encodes to 65 574 bytes against
32 768 bytes raw. The design holds up only because the intended input (eroded terrain shells, per
[`article.md`](article.md)) is already thin: the heightmap test generator fills roughly 2–3k voxels per chunk,
landing near 6×.

Volume Seeds fix exactly this degenerate case. The rest of this document establishes what can be changed safely,
and what is already broken.

### Findings

#### F1 · Blocking — `find_ca_seeds_ccl_fixed_kernel` is dead code and cannot execute as written

It is never launched anywhere in the repo — the encoder pipeline takes seeds from the host via
`uploadDataForTest()`. It also could not run through the existing dispatch path: it declares
`extern __shared__ uint16_t smem_labels_flat[]` (64 KB dynamic shared memory), but both
`CudaManager::launchKernel` overloads hardcode `sharedMemBytes = 0` in the `cuLaunchKernel` call. 64 KB dynamic
SMEM additionally requires an opt-in `cuFuncSetAttribute(CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, …)`
that does not exist in the codebase.

**Impact on the upgrade:** the component the volumetric CCL was going to extend has never run. It needs to be
treated as a greenfield kernel, and `launchKernel` needs a shared-memory parameter before any dynamic-SMEM kernel
can be dispatched.

> `src/kernels/voxel_encoder.cu:8–19` · `src/compute/cudaManager.h:207, 230`

#### F2 · Correctness — seed-finder count can exceed the seeds actually written

`atomicAdd(&smem_seed_count, 1)` increments unconditionally, but the store is guarded by `if (s_idx < 1024)`.
The kernel then publishes the *unclamped* counter to `out_seed_counts[chunkIdx]`. A chunk with more than 1024
roots therefore reports more seeds than exist in the buffer, and the encoder megakernel reads past them into
neighbouring chunks' data.

> `src/kernels/voxel_encoder.cu:136–139, 146`

#### F3 · Interface — seed finder and encoder disagree on seed-buffer layout

The finder writes *strided*: `out_temp_seeds[chunkIdx * 1024 + s_idx]`. The encoder reads *packed*:
`in_seeds[in_seed_offsets[chunkIdx] + i]`, where offsets come from a host-side prefix sum. No compaction pass
exists to bridge them. Wiring the two together requires an exclusive scan over the seed counts plus a gather —
the same `compute::algo::exclusiveScan` already used for chunk sizes.

> `src/kernels/voxel_encoder.cu:118, 138` vs. `217–222`

#### F4 · Format — `VoxelBitstreamHeader::reserved[2]` ships uninitialised VRAM

Both packers write only `header[0]` (chunkCount) and `header[1]` (totalSizeBytes). Bytes 8–15 of every stream
are whatever was previously in the device allocation. This must be zeroed *before* those 8 bytes can be used as
a format-version or feature-flag field — see §2.3.

> `src/kernels/voxel_encoder.cu:447–454, 915–920`

#### F5 · Dead field — TOC spatial coordinates are placeholders and are never read

The packer writes `chunkX = chunkIdx, chunkY = 0, chunkZ = 0`. The decoder ignores all three and addresses its
output purely by `blockIdx.x * 32768`. That is 8 bytes per chunk of already-allocated, already-transferred,
currently-wasted space — the most natural home for a volume section descriptor.

> `src/kernels/voxel_encoder.cu:458–460, 564, 623`

#### F6 · Capacity — the payload staging buffer has exactly zero headroom

`d_outTempPayloads` is sized at one `uint16` per voxel, and the write is clamped by
`if (write_ptr < chunk_base_1d + 32768)` — but `smem_chunk_head` accumulates the unclamped count regardless.
Today this is safe only because the child-mask arbitration guarantees each voxel is emitted exactly once, so a
solid chunk lands on 32 768 entries precisely. Any scheme that emits more than one entry per voxel silently
truncates and produces a corrupt stream with a plausible-looking header.

> `src/kernels/voxel_encoder.cu:364–369, 396` · `src/compute/cuda/voxelEncoder.cpp:15`

#### F7 · Robustness — decoder never bounds-checks `read_ptr` against `payload_count`

Both `mega_cellular_decoder_kernel_256` and `transcode_ca_to_staging_uint4_kernel` advance `read_ptr` once per
set wave bit with no upper bound. A truncated or malformed stream reads out of bounds rather than failing
cleanly. Relevant because the volumetric decode adds a second reader over the same region.

> `src/kernels/voxel_encoder.cu:619–621, 786–788`

#### F8 · Ambiguity — one TOC struct, two incompatible field meanings

The CA stream packs `toc[4]` as two `uint16`s (`seedCount`, `payloadCount`). The transcoded uint4-tile stream
writes the same word as a single `uint32` `density_count`. The two formats are structurally indistinguishable —
same magic-free header, same 20-byte entries — yet a decoder reading the wrong one gets a garbage seed count
rather than an error. Adding a third variant (volumetric) makes an explicit format tag mandatory, not optional.

> `src/kernels/voxel_encoder.cu:465–467` vs. `929`

#### F9 · Drift — two divergent declarations of the same wire struct

The engine header names the last field `payloadCount`; the CPU reference used by every test names it
`totalElements`, in a separate `compute::cpu` copy of both structs. The layouts agree today, so tests pass — but
the wire format has no single source of truth, and a volumetric field added to one will not appear in the other.

> `src/compute/cuda/voxelCodec.h:22` vs. `tests/reference/cpu_voxel_codec_common.h`

#### F10 · By design — the fixed 32-iteration CCL under-converges, and that is safe

Min-label propagation over a 32³ chunk needs up to ~93 iterations for a straight path and more for a winding
one. After 32 iterations a voxel is a "root" if its own index is minimal within radius 32, so the kernel returns
a *superset* of true component roots. Over-seeding is harmless — the CA's `visited` mask plus the child-mask
arbitration (see §1.4) guarantee each voxel is still emitted exactly once — it just costs 2 bytes per redundant
seed. **Under-seeding would be fatal; over-seeding is not.** This asymmetry is the key licence the volumetric
design leans on.

> `src/kernels/voxel_encoder.cu:57–115`

---

## 01 — Phase 1: codec tracing & execution flow

### 1.1 Chunk geometry and addressing

A chunk is 32³ = 32 768 voxels of `uint8` density. The flat index is `idx = z + x·32 + y·1024`, so **Z is the
fastest-varying axis**. Every kernel exploits this: a full Z-column of 32 voxels becomes one `uint32` bitmask,
and the chunk becomes a 32×32 grid of such columns. Occupancy is `density > 0`; density 0 *is* air, so there is
no separate occupancy channel and no representable "solid but zero-density" voxel.

Both megakernels launch `Grid(chunkCount), Block(256)` — one block per chunk. Each thread owns **four columns**
via a 2×2 tiling of 16×16 sub-tiles (`TILE_X/Y = {0,16,0,16}`, `tx = tid%16`, `ty = tid/16`), so 256 threads
cover all 1024 columns. This mapping is identical in the encoder, decoder and transcoder, which is what makes the
payload ordering agree across them.

### 1.2 Encoder lifecycle

`VoxelEncoder::executeKernelsForTest()` runs four stages on the main stream. Note that stage 0 — seed
discovery — happens **on the host**, not on the GPU.

| # | Stage | Kernel / call | Grid × Block | Produces |
| --- | --- | --- | --- | --- |
| 0 | Seed upload *(host)* | `uploadDataForTest()` | — | Flattened seeds, per-chunk counts, per-chunk offsets (host prefix sum) |
| 1 | Wavefront traversal | `mega_cellular_encoder_kernel_256` | N × 256 | `uint16` payloads (stride 32768/chunk), payload counts |
| 2 | Chunk sizing | `compute_chunk_sizes_kernel` | ⌈(N+1)/256⌉ × 256 | `size[i] = seedCount[i] + payloadCount[i]`, in uint16 elements |
| 3 | Exclusive scan | `algo::exclusiveScan (N+1)` | recursive, 1024 | Global element offsets; the total lands at index `N` |
| 4 | O(1) packing | `pack_bitstream_kernel_optimized` | N × 256 | Final dense bitstream: header, TOC, per-chunk sections |

#### Inside the encoder megakernel

Shared memory is three 35×35 `uint32` planes — `geometry`, `visited`, `wave_in` — about 14.7 KB total. The 35×35
rather than 32×32 is a **+2 / +1 halo**: seeds are injected at `[sy+2][sx+2]` so that the widest stencil reads,
`[sy-2][sx]` and `[sy+1][sx+1]`, stay in bounds without any per-access clamping. The halo cells are
zero-initialised and never written, which is exactly the semantics wanted — **outside the chunk reads as air**,
so every chunk encodes independently.

The loop body is three passes separated by barriers, repeating until the wave dies:

1. **Prefix sum.** Each thread popcounts its four wave registers, a `__shfl_up_sync` scan gives the intra-warp
   offset, warp 0 scans the 8 warp totals, and every thread derives a unique `write_ptr`. This is what makes
   payload order deterministic and reproducible on the decode side without storing any indices.
2. **Send + gather.** Computes the six child masks `m0…m5`, ORs the Z-children into `reg_z_out`, then walks the
   set bits of the wave with `__ffs` and writes one `uint16` per bit:
   `payload = child_mask | (density << 6)`.
3. **Publish.** Writes the new wave and visited registers back to shared memory at the +2 offset, bumps
   `smem_chunk_head`, and calls `__syncthreads_count()` — which both barriers and reduces the "any thread still
   active" predicate in one instruction. That count is the loop condition.

The important structural property: **shared memory is only read during pass 2 and only written during pass 3.**
The wavefront advances in lockstep — every cell sees the same generation of neighbour state — which is what
allows the arbitration below to be evaluated redundantly by both parent and child without a race.

### 1.3 Decoder lifecycle

`mega_cellular_decoder_kernel_256` is a single kernel, one block per chunk, and it mirrors the encoder's pass
structure exactly — *the same prefix sum, over the same thread-to-column mapping, in the same order*. That is the
entire decompression trick: the decoder recomputes the write cursor the encoder used, so no offsets are stored.

- **Seed load.** Seeds are unpacked (`sz = s%32`, `sx = (s/32)%32`, `sy = s/1024`) and `atomicOr`'d into
  `smem_wave_in`. No halo here — the decoder uses a 32×33 plane and guards with explicit `cx < 31` style tests.
- **Per step:** identical prefix sum → `read_ptr`; then for each set wave bit, read one mask byte and one density
  byte, write the density to global memory, and scatter the six child bits — XY children via `atomicOr` into
  `smem_wave_out`, Z children into the thread's own `reg_z_out` register (no atomic needed; Z lives inside the
  thread's own column word).
- **Termination.** `active_wave = __syncthreads_count(my_active > 0)`. The loop ends when no cell has an outgoing
  child bit — i.e. the traversal record is exhausted. There is *no* iteration cap and no explicit end marker;
  termination is purely data-driven from the masks.

The decoder tracks no `visited` set at all. It doesn't need one: it only ever moves where a stored child bit
tells it to, and the encoder guaranteed those pointers form a spanning forest.

> **Undocumented contract.** The decoder **never clears its output buffer** — air voxels are simply not written.
> The caller must `cuMemsetD8(d_out, 0, …)` first. This is asserted by
> `RobustnessTest.DirtyVramDecodingContract` but is not stated in `VoxelDecoder::decodeBatchAsync`'s doc comment.
> Worth fixing while the file is open.

### 1.4 How the wavefront avoids collisions

Each payload byte's low 6 bits say which neighbours this voxel is responsible for spawning. For that to be a
valid spanning tree, **every child must have exactly one parent** even when several wavefronts arrive
simultaneously. The `m0…m5` masks implement a complete fixed-priority arbitration in pure bitwise logic — each
candidate parent excludes itself if a higher-priority parent of the same target is also active this step.

```
                 m2 (−Y · 3rd)
                      │
                      ▼
  m0 (−X · 1st) ──►  ┌───┐  ◄── m1 (+X · 2nd)
                     │ T │
  m4 (−Z · 5th) ──►  └───┘  ◄── m5 (+Z · 6th)
                      ▲
                      │
                 m3 (+Y · 4th)

Priority is total and fixed. Each lower-priority parent masks itself out
when a higher-priority parent of the SAME target is also waving:

    m1 &= ~W[cx−2]
    m2 &= ~(W[cy+1][cx−1] | W[cy+1][cx+1])
    m3 &= ~(W[cy−1][cx−1] | W[cy−1][cx+1] | W[cy−2][cx])
    m4 &= ~(zN >> 1)
    m5 &= ~(zN << 1) & ~(w << 2)
```

Every exclusion term names exactly the higher-priority neighbours *of the target*, expressed in the parent's own
coordinate frame — which is why they look asymmetric. `m5`'s `~(w << 2)` term, for instance, excludes the case
where the target's −Z neighbour is in the same column and already claiming it via `m4`. Verified consistent
between `voxel_encoder.cu:329–345` and the CPU reference at `cpu_voxel_encoder.h:113–118`.

This arbitration is what makes over-seeding safe (F10): two seeds inside one component produce two wavefronts
that collide, and the collision resolves deterministically to a single parent. It is also the invariant that the
volumetric design must not break.

### 1.5 Degenerate chunks

| Case | Encoder behaviour | Encoded size | vs. 32 KB raw |
| --- | --- | --- | --- |
| **Fully empty** (pure air) | Zero seeds supplied → wave never starts → `payloadCount = 0`. The chunk contributes only its TOC entry. | 36 B (hdr 16 + toc 20) | 910× |
| **Fully solid** (32³ filled) | One seed; the CA visits all 32 768 voxels and emits one payload each. Uses the temp buffer to its exact capacity, with zero bytes to spare (F6). | 65 574 B | **0.50×** |
| **Heightmap shell** (typical) | ≈2 500 solid voxels in a 1–3 voxel thick surface layer. | ≈5 KB | ≈6.5× |

Both degenerate paths are covered by tests (`RobustnessTest.EmptyChunkHandling` asserts the 36-byte figure
exactly; `SolidChunkHandling` asserts round-trip fidelity but not size). The empty-chunk path also short-circuits
on the decode side — `if (seed_count == 0 && payload_count == 0) return;` — a uniform, block-wide early return,
so it is barrier-safe.

> **Latency, not just bytes.** The solid chunk is also the worst case for *time*. Every CA step costs a full
> block-wide prefix sum and three `__syncthreads`, and a wave starting at the centre of a solid 32³ needs on the
> order of 48 steps to reach the far corners. Volume Seeds shorten the critical path as much as they shrink the
> payload — the flood phase resolves an entire Z-column per step instead of one voxel.

---

## 02 — Phase 2: bitstream & memory layout

There are **two** distinct formats in the tree sharing one header/TOC shape (F8). Format A is the CA stream that
the encoder produces and the decoder consumes. Format B is the transcoded uint4 tile stream used for rendering.
The volumetric work concerns Format A.

### 2.1 Format A — the CA bitstream, byte for byte

```
┌──────────┬───────────────────┬──────────────────────────────────────────┐
│  HEADER  │     TOC × N       │            DATA SECTION                  │
│   16 B   │    20 B each      │   uint16-granular, chunk-major           │
└──────────┴───────────────────┴──────────────────────────────────────────┘
                                 │                                      │
                    ┌────────────┘                                      │
                    ▼                                                   ▼
          ┌──────────────┬────────────────────┬────────────────────┐
          │    seeds     │    child masks     │     densities      │
          │  uint16 × S  │     uint8 × P      │     uint8 × P      │
          └──────────────┴────────────────────┴────────────────────┘

  one chunk = 2·(S + P) bytes, structure-of-arrays
  masks[i] and densities[i] describe the same voxel
```

The per-chunk section is a structure of arrays, not interleaved records — the packer splits the encoder's
temporary `uint16` into two byte planes so the decoder's two reads are each fully coalesced.

| Offset | Size | Field | Written as | Notes |
| --- | --- | --- | --- | --- |
| 0 | 4 | `chunkCount` | `header[0]` | N |
| 4 | 4 | `totalSizeBytes` | `header[1]` | `16 + 20N + 2·Σ(S+P)` |
| 8 | 8 | `reserved[2]` | *never written* | **Uninitialised VRAM (F4)** |
| 16 + 20i | 4 | `chunkX` | `toc[0] = chunkIdx` | Placeholder; never read |
| 20 + 20i | 4 | `chunkY` | `toc[1] = 0` | **Free — 4 B/chunk (F5)** |
| 24 + 20i | 4 | `chunkZ` | `toc[2] = 0` | **Free — 4 B/chunk (F5)** |
| 28 + 20i | 4 | `dataOffset` | `toc[3]` | Absolute byte offset from stream start |
| 32 + 20i | 2 | `seedCount` | `toc[4] & 0xFFFF` | S — max 1024 by allocation |
| 34 + 20i | 2 | `payloadCount` | `toc[4] >> 16` | P — max 32 768, fits uint16 |

#### Payload bit layout

Inside the encoder the payload is a transient `uint16` — `child_mask | (density << 6)` — split into the two byte
planes at pack time. The mask occupies only 6 of its 8 bits:

```
mask byte:  [ 7 ][ 6 ][ 5 ][ 4 ][ 3 ][ 2 ][ 1 ][ 0 ]
             ~~~~~~~~  -Z   +Z   -Y   +Y   -X   +X
             ^^^^^^^^
             2 bits FREE — never written, never read

seed word:  [15][14 .............................. 0]
             ^^^  voxel index 0..32767
             1 bit FREE — index can never exceed 0x7FFF
```

Offsets are computed in `uint16` elements and doubled, so every chunk section begins on an even byte and the
`uint16*` cast on the seed array is always aligned. `16 + 20N` is even for all N, so the data section itself is
2-byte aligned but **not** 16-byte aligned — unlike Format B, which explicitly rounds up.

### 2.2 Format B — transcoded uint4 tiles (for contrast)

Same 16-byte header, same 20-byte TOC entries, but the data section starts at `(16 + 20N + 15) & ~15` and each
chunk is a fixed 4 608-byte prologue plus a dense density run: 256 × `uint4` tile masks (4 096 B) + 256 ×
`uint16` tile offsets (512 B) + one byte per occupied voxel, the whole chunk padded to 16 bytes. Critically,
`toc[4]` here is a *single uint32 density count*, not the seed/payload pair — the collision described in F8.

### 2.3 Where the Volume Seed identifier should go

Four candidate sites exist. The recommendation is to use the first two together, and explicitly *not* the fourth.

| Site | Free space | Cost | Verdict |
| --- | --- | --- | --- |
| **Bit 15 of the seed word** (`seed & 0x8000` = volume seed) | 1 bit/seed | 0 bytes | **Primary.** Voxel indices max at 0x7FFF, so bit 15 is structurally free. Old streams decode unchanged under a new decoder (the bit is always 0). Requires no layout change at all. |
| **TOC `chunkY` / `chunkZ`** → volumeSeedCount, volumeSectionOffset | 8 B/chunk | 0 bytes | **Secondary.** Already allocated, already transferred, currently written as literal 0 and never read. Lets the decoder find and size the volume section in O(1) without walking the seed array. |
| **Mask bits 6–7** | 2 bits/voxel | 0 bytes | **Hold in reserve.** Useful later for per-voxel fill semantics, but 2 bits × P is a lot of latent capacity to spend on a per-component concept. |
| **New payload section** | — | ≥4 B/volume | **Needed anyway** for the per-volume density + flags record, but it should be *located* via the TOC fields above rather than by an implicit convention. |
| **`header.reserved[2]`** | 8 B/stream | 0 bytes | **Fix before use.** Currently uninitialised (F4), so it cannot discriminate old streams from new ones until the packer zeroes it. Once zeroed it is the right home for a magic + version word that also resolves the Format A/B ambiguity (F8). |

> **On "backward compatibility".** Worth being precise about which direction is preserved. The seed-bit-15 scheme
> gives **backward** compatibility — a new decoder reads every existing stream correctly, because the bit is
> provably zero in all of them. It does *not* give forward compatibility: an old decoder fed a volumetric stream
> would compute `sy = (0x8000+idx) / 1024` and write out of bounds. Since the encoder and decoder ship together
> and nothing persists these streams to disk today, that is the right trade — but it is an argument for landing
> the `reserved[0]` version word in the same change, so a stale decoder can reject rather than corrupt.

---

## 03 — Phase 3: volumetric integration strategy

The goal is to stop paying 2 bytes per interior voxel. The mechanism: classify each chunk into a **shell** (solid
voxels touching air) and an **interior** (solid voxels whose six neighbours are all solid), encode the shell with
the existing CA, and replace each homogeneous interior component with a single 4-byte Volume Seed that the
decoder floods.

| Metric (fully solid 32³ chunk) | Value |
| --- | --- |
| Shell voxels remaining | 5 768 |
| Interior voxels eliminated | 27 000 |
| Encoded size after | 11 578 B → **2.83×** |
| Improvement on this case | **5.7×** |

Thin-shell terrain is unaffected, because it has almost no interior; the change is strictly a win on the cases
that currently lose.

### 3.1 The watertightness invariant

Everything downstream rests on one property, and it is worth stating as the design's central claim:

> **Invariant.** Define `interior = solid ∧ (all six 6-neighbours solid)`, treating out-of-chunk as air. Then
> **any 6-connected path from an interior voxel to air must pass through a shell voxel** — because the first
> non-interior voxel on that path is by definition solid with an air neighbour.
>
> Therefore a 6-connected flood launched from an interior seed, blocked by shell voxels, is *self-limiting*. The
> decoder needs no geometry information to bound it, and the flood physically cannot escape into air. Chunk faces
> are safe for free: a solid voxel on a face has an out-of-chunk neighbour, which counts as air, so face voxels
> are always shell.

This is what makes the decode phase ordering non-negotiable: **shell first, then flood.** Discussed in §3.4.

### 3.2 Encoder: classification and 3D CCL

Classification is nearly free and needs no atomics or iteration. With Z-columns already in registers as `uint32`,
the interior mask for a column is a single chain of bitwise ops:

```cpp
// G = this column, GXM/GXP/GYM/GYP = the four XY-neighbour columns
uint32_t interior = G & (G << 1) & (G >> 1)
                      & GXM & GXP & GYM & GYP;
uint32_t shell    = G & ~interior;
```

Note the `(G << 1)` / `(G >> 1)` terms shift zeros in at the column ends, which correctly marks z=0 and z=31
voxels as shell. That folds into roughly six LOP3s per column — call it one extra pass over shared memory,
negligible against the CA loop.

#### Labelling the interior

The existing `find_ca_seeds_ccl_fixed_kernel` should not be extended; it is unrunnable (F1) and its
one-`uint16`-label-per-voxel representation costs 64 KB of shared memory for a problem that fits in 4 KB.
Replace it with **bitplane label propagation over the interior set**:

- State is a 32×32 grid of `uint32` columns — 4 KB per plane, matching the CA's existing shared-memory shape and
  thread mapping.
- Each iteration: resolve Z-connectivity within each column in O(1) (§3.3), then merge with the four XY
  neighbours. Because Z is resolved instantly, the iteration count is bounded by the *XY* diameter (≤ 32 for a
  within-chunk component), not the 3D path length — the reason the current kernel's fixed 32-step cap was
  inadequate no longer applies.
- Terminate on `__syncthreads_count(changed) == 0`, exactly as the CA loop does. Keep a generous hard cap as a
  safety valve, and let it over-seed if it trips.
- Roots are cells whose label equals their own index. **Over-seeding remains safe** — a second volume seed inside
  an already-flooded component just re-lights cells that are already set, and `atomicOr` makes that idempotent.
  Under-seeding would leave a hole, so the convergence check must be a real check, not a fixed count.

#### Homogeneity, and the fallback

A Volume Seed carries one density for the whole component, so a component only qualifies if all its voxels share
a density. After labelling, one more pass computes per-root `atomicMin`/`atomicMax` of density in shared memory;
components where min ≠ max are **demoted back into the shell set** and encoded by the CA exactly as today.
Lossless in every case, with graceful degradation rather than a correctness cliff. In practice eroded rock
interiors are saturated at a constant value, so the fallback should be rare — but it must exist, and it needs a
test with a density gradient through a solid block.

The shell also needs its own CCL pass to produce shell seeds, for the same reason it does today: shell components
are not guaranteed 6-connected to each other. Both passes can share one kernel and one set of shared-memory
planes.

### 3.3 CUDA concurrency: why no queues and no global atomics

A general 3D flood-fill would suggest work queues — shared-memory queues with warp-aggregated `atomicAdd` for
slot allocation, spilling to a global queue on overflow. **That is the wrong instrument here**, for a specific
structural reason: the problem is already bit-parallel in Z and block-local in XY.

| Approach | Fit | Assessment |
| --- | --- | --- |
| Global memory atomics + work queue | Poor | Buys cross-block load balancing that a one-block-per-chunk decomposition does not need, and pays global atomic latency plus queue-management divergence for it. Only justified if flood fills ever cross chunk boundaries — they cannot, by the §3.1 invariant. |
| Shared-memory queue, warp-aggregated | Poor | A queue stores one entry per active voxel. The bitplane stores 32 voxels per `uint32`. For a dense interior the queue is strictly worse in both footprint and divergence, and it discards the free Z-parallelism. |
| **Bitplane wavefront + smem `atomicOr`** | **Correct fit** | Reuses the decoder's proven structure verbatim: 4 columns per thread in registers, XY propagation via `atomicOr` into shared memory, Z propagation entirely in-register (no atomic — a thread owns its whole column), termination via `__syncthreads_count`. No new synchronisation primitives, no new failure modes. |
| Warp-level primitives (`__shfl`, ballot) | Already in use | The prefix sum is already `__shfl_up_sync`-based. Nothing in the flood needs cross-lane data movement beyond what the existing scan does — the tile mapping puts XY neighbours in different threads, which is what shared memory is for. |

#### The Z-axis optimisation

Within a column, flooding from a seed bit through a contiguous run of valid bits can be done in constant time
with carry propagation, instead of a shift loop:

```cpp
// Fill upward from bit b within the run of V containing b:
//   the ADD's carry chain propagates through the run and stops at the first 0
uint32_t s       = 1u << b;
uint32_t fill_up = ((V + s) ^ V) & V;

// Downward: mirror the word, repeat, mirror back
uint32_t Vr      = __brev(V);
uint32_t sr      = __brev(s);
uint32_t fill_dn = __brev(((Vr + sr) ^ Vr) & Vr);
```

Four instructions replace up to 32 shift-and-mask iterations, and it turns each CA step from "advance one voxel
in every direction" into "advance one voxel in XY, resolve Z completely". That is where the latency win on solid
chunks comes from.

**This needs a unit test before it is trusted.** The identity is standard but the edge cases — seed at bit 0 or
31, run touching the word boundary, `V` all-ones causing the add to overflow out of the word — are exactly the
ones a 32³ chunk hits constantly. A brute-force comparison against the naive shift loop over all `(V, b)` pairs
for a few million random words is cheap and settles it.

### 3.4 Decoder: shells first, then volumes

Of the three orderings in the brief — shells first, volumes first, or simultaneous — only **shells first** is
correct, and the invariant in §3.1 is why.

- **Volumes first** is impossible: the flood needs boundaries to stop at, and the only record of where the
  boundary is *is* the shell. Without it the flood fills the entire chunk.
- **Simultaneous** is a race: a flood front arriving at a cell before the shell wavefront has marked it would
  leak through into air, and whether that happens depends on the relative speed of two wavefronts — i.e. on the
  data. Non-deterministic corruption, the worst possible failure mode.
- **Shells first** gives the flood a complete, closed boundary before it starts, at the cost of one extra
  block-wide barrier between the phases. That barrier is free relative to the CA steps it separates.

The occupancy state the flood tests against already exists and costs nothing extra:
`transcode_ca_to_staging_uint4_kernel` maintains `smem_final_mask[32][33]` — a 4 KB accumulated bitplane of every
voxel the CA has written. The main decoder does not currently keep one, so it gains 4 KB of shared memory. The
flood then reads that plane as its barrier, and writes into it as it goes, so a voxel is never written twice.

```
  PHASE A · shell                    │      PHASE B · volumes
  ─────────────────────────          │      ─────────────────────────
  seeds where (s & 0x8000) == 0      │      seeds where (s & 0x8000)
  existing CA loop, unchanged        │      density from volume record
  reads masks[] + densities[]        │      barrier = smem_final_mask
  writes out_densities               │      Z: carry-chain fill, O(1)
  accumulates smem_final_mask        │      XY: atomicOr into smem
                                     │
  terminates: no child bits left     │      terminates: no new bits
  ≈ shell diameter steps             │      ≈ XY diameter steps
                                     │
                        __syncthreads()
                     boundary complete

  Phase B reads no per-voxel payload at all — its entire input
  is one 4-byte record per volume.
```

### 3.5 Proposed wire changes

```cpp
header.reserved[0]  = 'W' | ('C'<<8) | (VERSION<<16);   // fix F4, resolve F8
toc.chunkY          = volumeCount;                       // was literal 0
toc.chunkZ          = volumeSectionByteOffset;           // was literal 0, relative to dataOffset

// per-chunk section, appended after densities[]:
struct VolumeRecord {      // 4 bytes
    uint16_t seedIndex;    // bit 15 set; low 15 bits = voxel index
    uint8_t  density;      // uniform density for the whole component
    uint8_t  flags;        // reserved, must be 0
};
```

Per-chunk size becomes `2·(S + P) + 4·V`. The scan in `compute_chunk_sizes_kernel` works in `uint16` elements, so
a volume record is 2 elements — the existing scan needs only its input widened, not restructured.

### 3.6 Sequencing

The prerequisites are not optional — three of them are correctness bugs that the new code would inherit and
amplify.

1. ✅ **Unblock dynamic shared memory.** `compute::DynamicSharedMem` overloads of `CudaManager::launchKernel`,
   with a cached `cuFuncSetAttribute` opt-in past 48 KB and a device-ceiling check that refuses the launch rather
   than running a kernel with less memory than it indexes (F1).
2. ✅ **Unify the wire struct and zero `reserved`.** `voxelCodec.h` is now the single declaration, included by the
   engine, the CPU references, and `voxel_encoder.cu` itself. Both packers write a magic/format/version tag into
   `reserved[0]` (F4, F8, F9).
3. ✅ **Fix the seed-count overflow and add the compaction pass.** The finder publishes the written count and
   reports the shortfall separately; `compact_seeds_kernel` plus an exclusive scan bridge strided → packed (F2, F3).
4. ✅ **Size the payload buffer with headroom** (F6) and **bounds-check the decoder** (F7). Payload stride is now a
   kernel parameter with 1024 slots of slack, clamped and reported; both decode loops refuse to read past
   `payload_count`.
5. ✅ **Then** land classification + interior CCL on the encoder, and Phase B on the decoder, behind the version word.
   `classify_and_seed_volumes_kernel` splits shell from interior, labels both with the run-based bitplane CCL
   (§3.2), demotes non-homogeneous components, and emits volume records; `VoxelEncoder::encodeVolumetric()` drives
   it, and the CA megakernel now takes the shell as its geometry set. The decoder and the uint4 transcoder share
   one `volume_flood_phase_b()` after their CA loop. A stream without records is byte-identical to before, so the
   pure-CA path — and `EquivalenceTest`'s byte-for-byte CPU/GPU comparison — is untouched.

   Two deviations from the sketch above, both deliberate:
   - **Labels are per run, not per voxel.** A run of set bits in a column is 6-connected by construction, so
     1024 columns × 16 slots (the most runs a 32-bit column can hold) is the whole state at 32 KB, and a run's
     slot is its rank among the column's runs — derivable by any thread from the column mask, so no lookup table
     is needed to reach a neighbour's label. The kernel stays inside static shared memory (~45 KB) rather than
     asking for the 64 KB the per-voxel form would need.
   - **Homogeneity is tested against the root's density**, not with per-component `atomicMin`/`atomicMax`. It is
     the same predicate as min == max, and it costs one shared bit per component instead of a pair of
     accumulators keyed by root.

   One case the sketch did not cover: if the interior labelling does not converge inside its cap, the chunk gives
   its **whole** interior back to the CA. Partial labels would split one component into several records, and two
   records of different densities flooding the same region is a race with no right answer. Over-seeding is only
   safe for the shell, where a second seed re-lights cells the first already reached.

> **Tests worth writing first** — all landed in `tests/suites/test_volumetric_prep.cpp`:
> - ✅ Carry-chain Z-fill vs. naive shift loop: every single-run and two-run pattern exhaustively, plus ~2.45M
>   random `(column, seed)` pairs across five densities. See `tests/support/z_fill.h`.
> - ✅ Solid 32³ chunk: shell/interior split asserted at 5 768 / 27 000, current cost pinned at 65 574 B.
> - ✅ Solid block with a density gradient — interior min ≠ max, so the homogeneity fallback must trigger.
> - ✅ Hollow shell: the cavity is asserted to stay air, and no interior voxel may touch air.
> - ✅ Two disjoint interiors at different densities — each homogeneous alone, so two records, not one.
> - ✅ Plus the repaired GPU seed path end to end, which is what proves F1–F3 are actually fixed.
>
> **Landed with the upgrade** — `VolumetricCodec.*` in the same file, each demanding an exact round trip:
> - Solid chunk: 1 seed, 5 768 shell payloads, 1 record, **11 578 B** (5.67× against the pure CA's 65 574).
> - Hollow shell: the flood stops at the inner surface and the cavity decodes as air.
> - Disjoint interiors: one record each at 111 and 222, not one merged fill.
> - Gradient block: zero records, every voxel back in the shell, same bytes as before the upgrade.
> - Mixed batch: three chunks with different section sizes, which is what exercises the packer's offsets.
> - The uint4 tile transcoder rebuilds a flooded interior too, so the render path sees the same voxels.

---

*Audit performed against `develop` at `35c0691`, reading `src/kernels/voxel_encoder.cu`,
`src/compute/cuda/voxel{Codec,Encoder,Decoder,TranscoderToUint4}.*`, `src/compute/cudaManager.h`, the CPU
references under `tests/reference/`, and the codec test suites. Size figures for the empty and solid cases are
derived from the packing arithmetic and cross-checked against `RobustnessTest.EmptyChunkHandling`'s asserted 36
bytes; the heightmap figure is estimated from the test generator's fill and has not been measured on device.
No code was modified.*

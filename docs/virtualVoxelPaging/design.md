# Virtual Voxel Paging — Technical Design Document

> ## ⚠️ HISTORICAL — superseded
>
> **This document describes an architecture the engine no longer has.** It is the ancestor of
> the current pipeline and is kept for its reasoning and its measurements, not as a description
> of the code. For what runs today, read
> [`docs/architecture/04-virtual-geometry.md`](../architecture/04-virtual-geometry.md) and
> [`docs/virtualGeometry/virtual-geometry-pipeline.md`](../virtualGeometry/virtual-geometry-pipeline.md).
>
> **What is still worth reading here:** §1's per-chunk Marching Cubes vertex distribution — it is
> still the derivation of the mesh pool's size classes — and §3's storage-hierarchy reasoning.
>
> **Name and shape changes since `6a6c1db`:**
>
> | this document | the engine today |
> |---|---|
> | `VoxelMeshCache` | `PingPongMeshCache` — two buffers plus a scratch, compaction instead of a free list |
> | `VoxelBakePipeline` + a job queue | `VirtualGeometryManager`, four phases, **no queue** (`0d82243` "the job queue is gone") |
> | `MeshBudgetRings::budgetVertices` | `MeshBudgetCeiling::budgetVertices`, and capacity is its only input |
> | threshold-driven compaction | unconditional, every frame |
> | `MeshBlockAllocator` backs the mesh cache | it backs `VramPacketManager` only — §5 already said so |
> | `voxelRenderManager.cpp:809` = `extractSmoothMesh` | line 2262 |
> | `rockModifierSystem.cpp:697` = `cuStreamSynchronize` | line 692 |
>
> §5's status table was already corrected once, in
> [`virtual-geometry-pipeline.md`](../virtualGeometry/virtual-geometry-pipeline.md) §9.

**Original status (at `6a6c1db`):** Phase 1 and Phase 2 implemented and unit-tested; draw-path
rewiring and the codec (Phase 3) still to come — see §5 for exactly where the line falls
**Scope:** move the voxel surface pipeline from *re-mesh-everything-every-frame* to
*bake-on-edit, cache the geometry, page the density through the WaveCA codec*
**Audited revision:** `develop` @ `6a6c1db`

> **Numbers in this document are measured, not estimated.**
> `tests/suites/test_mesh_cache_sizing.cpp` builds an 8×6×8-chunk world with a
> multi-octave heightfield and subtracted cave blobs, and reports the real
> per-chunk Marching Cubes vertex distribution. Re-run it with
> `CudaAlgoTests --gtest_filter=MeshCacheSizing*` before trusting any figure below.

---

## 0. Executive summary

Today the smooth-mesh path is a **stateless per-frame function of the density pool**.
`VoxelRenderManager::extractSmoothMesh()`
([voxelRenderManager.cpp:809](../../src/compute/svo/voxelRenderManager.cpp:809)) re-derives
the entire visible surface every frame: candidate scan → cost estimate → VRAM governor →
cell extraction → count/scan/generate, re-packing one shared vertex pool from offset zero.
That design is internally consistent and its own comments say so explicitly
([voxelRenderManager.cpp:926-945](../../src/compute/svo/voxelRenderManager.cpp:926)) — nothing
indexes the pool by chunk, so no invalidation is possible or needed.

The proposed model inverts every one of those properties:

| | Today | Proposed |
|---|---|---|
| Mesh lifetime | one frame | until the chunk is edited |
| Pool allocation | bump from 0, per frame | persistent per-(chunk, LOD) blocks |
| Density residency | **all of it, always** (1.14 GiB) | transient job arena (~10 MiB) |
| Density authority | the pool itself | WaveCA bitstream + CSG registry |
| Draw calls | 3 `DrawIndexedInstanced` | 3 `ExecuteIndirect` over N chunk records |
| GPU syncs per frame | **4+ blocking** | 0 |
| Invalidation | structurally impossible | **the whole problem** |

Three things make this tractable in this codebase specifically, and they are worth stating
before the design, because each removes a class of work that would otherwise dominate it:

1. **MC vertices are position-independent of their buffer offset.**
   `mc_shell_generate_kernel` writes positions in *LOD-grid voxel space*
   ([mc.cu:574](../../src/kernels/mc.cu:574)), and the world matrix is applied per LOD at draw
   time (`getWorldMatrix()`). A block of vertices is therefore **freely relocatable** inside the
   pool by a straight `cuMemcpyDtoD` — which is what makes online defragmentation legal.
2. **The index buffer is redundant.** `out_indices[writeIdx] = writeIdx`
   ([mc.cu:583](../../src/kernels/mc.cu:583)) — every mesh is an unwelded triangle soup with
   identity indices. It costs 4 B per 60 B vertex (6.25% of geometry VRAM) and buys nothing.
   Dropping it also removes the only thing that would make relocation require an index rebase.
3. **Density is already reproducible from the CSG registry.** `RockModifierSystem` replays
   every placement into any chunk on demand (`stampPlacementsInto`), and `TerrainCanvas` is the
   base field. So a compressed-page cache miss is *recoverable*, not fatal — which lets the
   codec be introduced as a fast path rather than as a new single point of failure.

---

## Phase 1 — Persistent mesh cache and VRAM allocation

### 1.1 What the current pipeline actually costs

Per frame, on the extraction stream, `extractSmoothMesh()` performs:

| Step | Cost |
|---|---|
| `refreshCandidateChunks()` | CPU scan of **327,680** macro-chunks × 8 neighbour probes, whenever `getTableVersion()` moved — and streaming bumps it on *every page allocation* |
| `buildChunkRequests()` | CPU pass over all candidates + counting sort |
| `mc_estimate_chunk_cost_kernel` ×3 | full re-estimate of every visible chunk |
| **`cuStreamSynchronize`** | [line 848](../../src/compute/svo/voxelRenderManager.cpp:848) |
| `extract_mc_cells_lod_kernel` ×3 | re-extract every cell in the world |
| **`cuStreamSynchronize`** | [line 908](../../src/compute/svo/voxelRenderManager.cpp:908) |
| `estimateGeometryAsync` ×3 | second, exact estimate |
| **`cuStreamSynchronize`** | [line 922](../../src/compute/svo/voxelRenderManager.cpp:922) |
| `generateMesh()` ×3 | count + scan + **`cuStreamSynchronize`** ([meshBuilder.cpp:129](../../src/compute/svo/meshBuilder.cpp:129)) + generate |

**Four or more full pipeline drains per frame** is the headline number, not the re-meshing.
Caching removes the work; it also removes the drains, and the second is worth more.

### 1.2 The allocator

Introduce `compute::render::VoxelMeshCache`, owning **one** persistent DX12 committed buffer
shared with CUDA (same `importDx12Buffer` path already used at
[voxelRenderManager.cpp:207](../../src/compute/svo/voxelRenderManager.cpp:207)). **No index
pool** — see §0.2; the draw becomes non-indexed `DrawInstanced`, which `IndirectVoxelPass`
already has a command signature for (`cmdSigDrawInstanced`).

```
struct MeshBlock {          // 16 B, one per (chunk, lod) that has geometry
    uint32_t firstVertex;   // offset into the shared pool, in vertices
    uint32_t vertexCount;   // exact, from the estimate pass
    uint32_t sizeClass;     // index into kSizeClasses -- what to return on free
    uint32_t generation;    // bake generation that produced it
};

struct ChunkMeshRecord {    // CPU-side, one per resident macro-chunk
    uint32_t  macroIdx;
    MeshBlock lod[SVO_MAX_LODS];
    uint8_t   state;        // Empty | Baking | Resident | Stale
    float     bakedAtDistance;
};
```

**Sub-allocation strategy: 1.25×-step size classes with segregated free lists.**
Not a general-purpose heap, and not a bump allocator. Four steps per octave,
64 → 131,072 vertices, 45 classes — `MeshBlockAllocator::sizeClasses()`.

**The step size is a measurement, and power-of-two lost.** Over the profiling
scene, internal fragmentation comes out as:

| table | classes | overhead |
|---|---|---|
| power-of-two | 12 | **1.48×** |
| 1.5× steps | 23 | 1.22× |
| **1.25× steps** | **45** | **1.09×** |

Power-of-two wastes 48% of the pool — nearly four times what this document
originally assumed (1.33×), and on a 512 MiB pool that is 165 MiB thrown away for
nothing. 45 free lists cost a `std::vector` header each. The finer table is also
what makes the "take a larger class whole rather than split it" policy cheap:
one step up is 25% of waste, not 100%.

Rationale for classes at all:

- **Allocation and free are O(1)** and lock-free-able. A bake job allocates on the CPU while
  the GPU is still meshing; a general free-list walk would be on the interactive path.
- **External fragmentation is eliminated by construction.** Every hole is exactly one size
  class and is immediately reusable by the next request in that class. This is the property a
  best-fit heap cannot give you, and it matters here because block lifetimes are *uncorrelated*
  — a chunk's mesh dies when the user edits it, in no relation to its neighbours.
- **Internal fragmentation is the price**, and it is bounded and measured — see the table
  above. At 1.25× steps it is 9%, close enough to a perfect allocator that a coalescing heap
  would not repay its complexity.

**Why not a bump allocator with per-frame compaction:** the pool is read by DX12 concurrently
with CUDA writing it. Any in-place move is a data race with an in-flight command list. See §1.4.

**Growth and eviction.** The pool is fixed at init (recommended default in §3.5). When a class's
free list is empty and the pool's tail is exhausted, the request goes to the **governor**, whose
role changes fundamentally:

> `VramBudgetManager` today redistributes a per-frame budget across the *visible* set
> ([vramBudgetManager.h:89](../../src/compute/memory/vramBudgetManager.h:89)). It becomes a
> **residency policy** over the *cached* set: rank resident blocks by
> `(distance, lod, framesSinceDrawn)`, evict the worst until the request fits. Its existing
> `evaluateAndRedistribute()` LOD-coarsening logic survives as the *bake-time* decision — which
> LODs to bake for a chunk at a given distance — rather than a per-frame one.

The critical policy consequence: a chunk near the camera keeps LOD0+1+2; a chunk at the
streaming rim keeps LOD2 only. Baking all three LODs unconditionally, as the brief describes,
is correct for *correctness* but must be paired with per-LOD eviction or the cache is sized by
the streaming radius at full resolution.

### 1.3 Fragmentation and the online compactor

Size classes remove external fragmentation but leave the pool **sparse** after a long editing
session: 40% utilisation with every class partially populated is a realistic steady state.
A background compactor reclaims it:

- Budgeted at `kCompactBytesPerFrame` (start at 4 MiB/frame ≈ 70k vertices).
- Picks the most-fragmented size class, relocates blocks from its tail-most partially-used
  region toward the pool head via `cuMemcpyDtoDAsync` on the bake stream.
- **Legal because of §0.1** — positions do not encode the buffer offset, and with the index
  buffer gone there is nothing else to rebase. A relocation is `memcpy` + one `firstVertex`
  update in the record table.
- **Copy-then-publish, never move-in-place.** The destination is a freshly allocated block; the
  record swap happens at a frame boundary; the source block enters the deferred-free queue
  (§1.4). This makes the compactor obey exactly the same rule as a bake, so there is one
  publication protocol, not two.

Only compact when `poolUtilisation < 0.6 && freeBytes < requestedBytes` — a healthy pool should
never pay for it.

### 1.4 Publication and lifetime — the core safety rule

> **No block that a submitted command list can reference is ever written.**

Every bake and every relocation writes into a *newly allocated* block. Publication is a CPU-side
record-table swap performed **at the top of a frame, before the render graph is built**. The old
block goes to a deferred-free queue keyed on the DX12 fence value at swap time, and is returned
to its size-class free list once `fence->GetCompletedValue()` passes it.

This reduces all cross-API synchronisation for the geometry pool to a single ordering
constraint, and it is why the cache does not need double-buffering: the geometry is
**append-only from the renderer's point of view**. Only the per-frame indirect argument buffers
keep the existing two-slot + shared-fence protocol
([editorVoxelWorld.cpp:488-521](../../src/editor/editorVoxelWorld.cpp:488)).

### 1.5 The draw path

`IndirectVoxelPass` currently issues three `DrawIndexedInstanced` calls with per-LOD VB/IB
views. It becomes three `ExecuteIndirect` calls (one per LOD, because each LOD needs its own
world matrix from `getWorldMatrix(lod)`):

```
D3D12_DRAW_ARGUMENTS {           // cmdSigDrawInstanced, already built
    VertexCountPerInstance = block.vertexCount,
    InstanceCount          = 1,
    StartVertexLocation    = block.firstVertex,
    StartInstanceLocation  = 0
}
```

A small CUDA kernel builds the argument array each frame from the GPU-resident record table,
performing frustum + distance culling as it compacts — which the current design cannot do at all
(it draws whatever the governor granted, unculled). The count buffer feeds `ExecuteIndirect`'s
count argument; one VB view covers the whole pool.

**Future simplification worth designing toward:** fold `2^lod * voxelSize` into the vertex
positions at generation time so all three LODs share one world matrix, collapsing this to a
single `ExecuteIndirect` over all chunks. Deferred — it changes `mc_shell_generate_kernel`'s
output convention and every consumer of it.

---

## Phase 2 — The event-driven bake pipeline

### 2.1 The lifecycle today

`RockModifierSystem::apply()` → `applyResolved()` → `rebuildAndRestamp()`
([rockModifierSystem.cpp:635](../../src/compute/svo/rockModifierSystem.cpp:635)):

```
materialise(chunks)            -- allocPage per chunk; may cuStreamSynchronize (line 382)
fenceAgainstPageClears()
flushTableToGPU(stream)
cuMemcpyHtoDAsync(chunk list)
restoreBaseField()             -- canvas_seed_chunks_kernel, or heightmap, or clearPage
stampPlacementsInto()          -- one kernel per placement, in layerOrder, additive before subtractive
  └─ regenerateMips()          -- LOD0→LOD1→LOD2 box filter
releaseEmptiedChunks()         -- cuStreamSynchronize (line 697!)
```

All of it on the **main stream**, synchronously inside the editor tick. Nothing flags anything
for re-meshing, by design — the header says so
([rockModifierSystem.h:40-47](../../src/compute/svo/rockModifierSystem.h:40)) — because writing
the pool *was* the notification. That sentence is the one this whole document invalidates.

### 2.2 Job model

```
struct BakeJob {
    uint64_t              generation;
    std::vector<ChunkRef> chunks;     // edit footprint ∪ dependency halo
    uint32_t              lodMask;    // which LODs to bake
    enum { Queued, Density, Estimating, Meshing, Encoding, Publishing } stage;
    CUevent               evtDensity, evtMesh, evtEncode;
};
```

**Two rules are load-bearing and both are easy to get wrong:**

**(a) The dependency halo.** `extract_mc_cells_lod_kernel` evaluates cells at
`gx..gx+1, gy..gy+1, gz..gz+1` ([render.cu:402-409](../../src/kernels/render.cu:402)), so a cell
owned by chunk *C* reads density from *C+X*, *C+Y*, *C+Z* and their diagonals. Therefore editing
chunk *N* invalidates the meshes of **N and its seven negative-direction neighbours**
(`N-x`, `N-y`, `N-z`, `N-xy`, `N-xz`, `N-yz`, `N-xyz`). A footprint of *k* chunks dirties up to
*8k* meshes. Omitting this leaves a one-voxel seam of stale geometry along every edit boundary —
a bug that will look like a mesher precision problem and will not be.

**(b) Coalescing.** A gizmo drag calls `apply()` **every frame**. Without coalescing a two-second
drag queues 120 bakes of the same chunks and the queue never drains. Rule: enqueueing a chunk
that is already `Baking` supersedes the in-flight job (bump `generation`); when a job completes,
its results are **discarded** if `job.generation != chunk.generation`. This single rule is what
makes interactive editing possible at all under this architecture.

### 2.3 The stream and event chain

Three streams beyond the existing main/async/streaming set:

| Stream | Work |
|---|---|
| `bakeStream` | density arena fill, CSG, mips |
| `meshStream` | estimate, cell extraction, count/scan/generate |
| `encodeStream` | WaveCA classify/CA/pack/copy-out |

```
── frame N, CPU ─────────────────────────────────────────────────────────
  edit arrives → footprint → ∪ halo → mark records Stale (KEEP DRAWING THE OLD MESH)
  → coalesce into BakeJob(gen++) → enqueue

── bakeStream ───────────────────────────────────────────────────────────
  wait(evtEditCommitted)                  // registry + page table flushed on main
  wait(streamer.tickDoneEvent)            // existing VoxelStreamer::fenceAgainst()
  arena.acquire(job.chunks)               // §3.2 -- NOT SvoManager::allocPage
  [for chunks with a cached bitstream]  decode_batch(pageIndices) → regenerateMips
  [for chunks without]                  canvas_seed_chunks_kernel
  stampPlacementsInto(dChunkList, …)       // unchanged, in CSG layerOrder
  regenerateMips(dChunkList, …)            // unchanged
  record(evtDensityReady)

── meshStream ──────────────────────────┐   ── encodeStream ─────────────
  wait(evtDensityReady)                 │     wait(evtDensityReady)
  mc_estimate_chunk_cost × lodMask      │     classify_and_seed_volumes
    → ONE DtoH of all per-chunk counts  │     compactSeeds
  record(evtEstimateDone)               │     mega_cellular_encoder_256
  ‥‥ poll evtEstimateDone (frame N+1) ‥‥│     compute_chunk_sizes → scan → pack
  CPU: cache.allocate() per (chunk,lod) │     DtoH bitstream → host arena
  extract_mc_cells → count → scan       │     record(evtEncodeDone)
    → mc_shell_generate → pool offsets  │
  record(evtMeshDone)                   │
                                        │
── frame N+1 or N+2, CPU, top of frame ─┴─────────────────────────────────
  if (cuEventQuery(evtMesh) && cuEventQuery(evtEncode) == CUDA_SUCCESS):
      if (job.generation == chunk.generation):  publish records; old blocks → deferred-free
      else:                                      free the new blocks, discard
      arena.release(job.pages)
```

**Never `cuStreamSynchronize` on the editor thread.** Completion is detected by `cuEventQuery`
polling at the top of the frame. This is the same discipline `VoxelStreamer` already enforces
and documents ([voxelStreamer.h:34-40](../../src/compute/svo/voxelStreamer.h:34)); the bake
pipeline must inherit it.

**Latency:** one to two frames from edit to visible geometry, because the estimate readback is
pipelined rather than waited on. During that window the *stale* mesh is still drawn — which is
precisely the virtual-texture behaviour the brief asks for, and is far better than the alternative
(a one-frame hole).

### 2.4 Required changes to existing code

| Site | Problem | Change |
|---|---|---|
| [rockModifierSystem.cpp:382](../../src/compute/svo/rockModifierSystem.cpp:382) | `cuStreamSynchronize` in `fenceAgainstPageClears` | `cuEventRecord`/`cuStreamWaitEvent` |
| [rockModifierSystem.cpp:697](../../src/compute/svo/rockModifierSystem.cpp:697) | `cuStreamSynchronize` in `releaseEmptiedChunks` | deferred release keyed on `evtMeshDone` |
| [meshBuilder.cpp:126-131](../../src/compute/svo/meshBuilder.cpp:126) | syncs to read the vertex total | take the exact count as a parameter — the estimate pass already computes it and shares its cell classification with the counter ([meshBuilder.h:38-41](../../src/compute/svo/meshBuilder.h:38)) |
| [mc.cu:583](../../src/kernels/mc.cu:583) | writes absolute identity indices | drop the index output entirely |
| `mc_shell_generate_kernel` | writes from vertex 0 of the passed pointer | fine as-is: pass `pool + firstVertex * 60`; but it must be dispatched **per chunk**, not per LOD-batch, so each chunk lands in its own block |
| `VoxelEncoder` | `m_stream = getMainStream()` fixed at init ([voxelEncoder.cpp:11](../../src/compute/cuda/voxelEncoder.cpp:11)); `getCompressedSizeBytes()` and `copyBitstreamToHost()` synchronise | per-call stream parameter; size read via the pipelined readback, not a sync |
| `VoxelEncoder` | single set of scratch buffers + one `d_bitstreamBuffer` → **not reentrant** | one job encoding at a time, or a pool of 2 instances |

---

## Phase 3 — Codec integration and the memory hierarchy

### 3.1 Tiers

| Tier | Contents | Medium | Sized by |
|---|---|---|---|
| **L0** | temp density pages (LOD0/1/2) | VRAM arena | max in-flight job chunks |
| **L1** | baked meshes | VRAM, persistent | residency governor |
| **L2** | WaveCA bitstreams | **host RAM** (authority) + pinned staging | the loaded world |
| **L3** | scene file | disk | — |

**Compressed bitstreams belong in host RAM, not VRAM.** The reasoning:

- A compressed chunk is kilobytes. A 327,680-chunk editor world at even 4 KiB average is
  **1.3 GiB** — it cannot live in VRAM, and the moment it could the world would be made bigger.
- The decode input is tiny and the transfer is trivially overlappable: 4 KiB over PCIe is
  sub-microsecond, versus a decode megakernel that is one thread block per chunk.
- Host RAM as the authority gives **save/load for free** — the bitstream *is* the serialised
  format — and survives a device-lost reset.

A **VRAM hot ring** (bitstreams for chunks within the streaming radius, say 8 MiB) is a
worthwhile later optimisation, not a starting requirement.

**Host-side storage layout.** Not one allocation per chunk — a million `std::vector<uint8_t>`
is a non-starter. Use the same size-class arena shape as the mesh pool (share the template):

```
struct CompressedChunk {
    uint32_t offset, sizeBytes;    // into the host arena
    uint16_t seedCount, payloadCount, volumeCount, volumeOffset;   // TOC fields
    uint64_t generation;
};
std::unordered_map<uint32_t /*macroIdx*/, CompressedChunk> m_residency;
```

### 3.2 The density arena

`SvoManager`'s pool stops being world storage and becomes a **transient arena**:

- Keep the page table as the *addressing* mechanism — every kernel resolves density through
  `getVoxelDensityLOD()` and that must not change.
- Add a fourth page-table state, `SVO_PAGE_COMPRESSED = 0xFFFFFFFC`, meaning *"real density
  exists but is not resident"*.
- The arena is `maxJobChunks` pages, laid out **exactly as the encoder expects its input** —
  `chunkCount × 32768` contiguous bytes for LOD0 — so `encodeVolumetric()` consumes the arena
  directly with no gather pass. This is free if designed in now and expensive to retrofit.

### 3.3 Decoder work required (concrete, from the audit)

`VoxelStreamer`'s header already lists most of these
([voxelStreamer.h:42-50](../../src/compute/svo/voxelStreamer.h:42)); confirmed and extended:

1. **No page indirection.** `mega_cellular_decoder_kernel_256` writes to
   `chunkIdx * 32768` ([voxel_encoder.cu:1183](../../src/kernels/voxel_encoder.cu:1183)).
   Add a `const uint32_t* pageIndices` parameter and scatter. *(Or: decode into the arena, whose
   layout is dense by construction — which makes this optional. Prefer the arena.)*
2. **No stream parameter.** `VoxelDecoder::decodeBatchAsync` uses a fixed `m_stream`. Add one.
3. **Axis convention.** The pool indexes `y*1024 + z*32 + x`
   ([svo_sampler.cuh:42](../../src/kernels/svo_sampler.cuh:42)); the codec indexes
   `y*1024 + x*32 + z` ([voxel_encoder.cu:1248](../../src/kernels/voxel_encoder.cu:1248)). The
   **round trip is self-consistent** — the CA's 6-neighbourhood is symmetric under an X↔Z
   relabelling, so encode(pool)→decode→pool is lossless — but it is a latent trap for anything
   that reads bitstream coordinates as world coordinates, notably `VoxelTranscoderToUint4`
   feeding the renderer. Either fix the convention or pin it with a round-trip test and a
   comment. Do not leave it undocumented.
4. **LOD0 only.** The decoder reconstructs 32³; `regenerateMips()` must follow on decoded pages.
5. **Batch container.** The encoder emits `header + TOC[n] + payloads`. Per-chunk storage should
   keep only the payload slice plus the TOC fields (in `CompressedChunk` above) and
   **synthesise a batch container on the fly** when decoding *k* chunks — a ~30-line host packer
   that gathers *k* payloads into pinned staging and writes the 16 B header + *k* × 20 B TOC.
   Storing a full container per chunk would waste 36 B/chunk and forbid batched decode.

### 3.4 The re-edit cycle, without stalling

The naive answer — *decode → CSG → re-encode on every edit* — is the wrong one, because the
encode is by far the most expensive stage (CCL classification + volume labelling + the CA
megakernel, [voxelEncoder.cpp:163-194](../../src/compute/cuda/voxelEncoder.cpp:163)). Two
mechanisms avoid paying it:

**(a) Hot-chunk pinning.** A chunk being actively edited holds a **pin** (refcount) on its arena
page. While pinned: no decode (density is already there), no encode, no free. A gizmo drag is
then `CSG → mesh` only — exactly the current cost minus the whole-world re-mesh.

**(b) Debounced encode.** The encode fires when a chunk is unpinned: on gizmo release, or after
~250 ms of no edits touching it, or under arena pressure. A two-second drag produces **one**
encode, not 120.

The recovery path deserves stating plainly: because `RockModifierSystem` can regenerate any
chunk from the placement registry and the canvas, **a missing or stale bitstream is never
fatal** — the bake falls back to `canvas_seed + stamp`. That makes the codec an optimisation
during bring-up and lets it be enabled per-chunk behind a flag.

> **Design for the day this stops being true.** The instant a freeform 3D sculpt brush exists —
> density the registry does not describe — the bitstream *becomes* the authority and the save
> format. The `generation` field and the host arena above are sized for that; the eviction
> policy must be, too (never evict a bitstream that is the only copy of user data).

### 3.5 VRAM accounting — the honest version

**Freed:** the resident density pools, at the shipping defaults (`maxPages = 32768`,
[simulationEngine.h:97](../../src/compute/simulationEngine.h:97)):

| Pool | Per page | Total |
|---|---|---|
| LOD0 (32³) | 32,768 B | **1024 MiB** |
| LOD1 (16³) | 4,096 B | 128 MiB |
| LOD2 (8³) | 512 B | 16 MiB |
| | | **1168 MiB (1.14 GiB)** |

**Replaced by:** an arena of, say, 256 chunks × 37,376 B = **9.1 MiB**. Net density saving
**≈ 1.13 GiB** — this is real, and it is the headline result.

**But the mesh cache grows to pay for it, and the measurement makes that much starker than
this document first assumed.** Today the geometry pool is `maxMcCells × 15 = 983,040`
vertices = **56 MiB VB + 3.75 MiB IB**, and it only ever holds the *visible* surface. A
persistent cache must hold the *loaded* surface at every baked LOD.

The measured distribution, per chunk that has any surface at all:

| | mean | median | p90 | p99 | max | bytes/chunk @60 B |
|---|---|---|---|---|---|---|
| LOD0 | 7,716 | 8,130 | 13,320 | 18,300 | 19,107 | 452 KiB |
| LOD1 | 1,988 | 2,070 | 3,390 | 4,494 | 4,701 | 116 KiB |
| LOD2 | 483 | 516 | 828 | 1,104 | 1,119 | 28 KiB |
| **all three** | | | | | | **592 KiB** |

**The first estimate in this document was off by 3.9×** — it guessed *V* = 2,000 and the real
figure is 7,716. The LOD ratios, on the other hand, are exactly as assumed: LOD1/LOD0 = 0.25
and LOD2/LOD0 = 0.06, so all three LODs together cost 1.31× LOD0 alone.

```
cacheBytes = surfaceChunks × 592 KiB × 1.09     (all LODs, measured class overhead)
           = surfaceChunks × 645 KiB
```

Two consequences worth stating plainly:

1. **Caching all three LODs for every loaded chunk is not affordable at scale.** 2,048 surface
   chunks is 1.26 GiB — the whole density saving, spent again. The residency governor is not
   an optimisation here, it is what makes the design solvent.
2. **The policy that falls out of the numbers** is asymmetric, because the LODs are: LOD1+LOD2
   together are 144 KiB per chunk, less than a third of LOD0's 452 KiB. So *keep LOD1+LOD2 for
   every loaded surface chunk, and LOD0 only inside the near band*. At 2,048 loaded chunks with
   512 in the near band that is 288 MiB + 226 MiB ≈ **514 MiB**, which is a sane default pool.

> **Net saving ≈ 1.13 GiB of density, minus a mesh cache of ~500 MiB under the policy above,
> against today's 60 MiB of geometry — call it 650–700 MiB, and it is a policy choice rather
> than a constant.** Dropping the redundant index buffer returns a further 6.25% of geometry
> VRAM and is already implemented.

The *other* saving is not measured in bytes: four per-frame pipeline drains and a
327,680-entry CPU candidate scan disappear, because the record table **is** the candidate list.

---

## 4. Synchronisation risks

Ranked by how quietly they fail.

**R1 — DX12 reading a block CUDA is rewriting.** The existing shared-fence protocol
([editorVoxelWorld.cpp:488](../../src/editor/editorVoxelWorld.cpp:488)) brackets the *whole
extraction*; it says nothing about an async bake landing mid-frame. **Mitigated by design**
(§1.4): bakes never write live blocks, publication is a frame-boundary record swap, frees are
fence-deferred. If any future code path writes a published block in place, this returns as
intermittent geometry corruption that no capture will reproduce. Put an assert on it.

**R2 — Non-resident density read by a kernel that does not expect it. RESOLVED: Cubes mode
becomes a cached representation too.** Introducing `SVO_PAGE_COMPRESSED` changes what
`getVoxelDensityLOD()` can return. The audit surface is mercifully small — density is read only
in [mc.cu](../../src/kernels/mc.cu) and [render.cu](../../src/kernels/render.cu) (physics uses
the canvas, not the pool) — but `extract_shell_voxels_lod_kernel` /
`mark_shell_voxels_kernel` read the pool every frame for the whole visible world and would
silently draw air.

The resolution is to stop treating Cubes as a second pipeline and treat it as **a fourth thing
the bake produces**, alongside the three mesh LODs: during the bake, while the density page is
still resident, extract the compacted `ShellInstance` list for the chunk, store it in its own
cached block, and free the density with everything else. The draw then reads a cached instance
buffer instead of the pool, exactly as the mesh path does.

This is a good trade beyond just unblocking the density freeing:

- A `ShellInstance` is 8 bytes against a 60-byte vertex, so a chunk's cube representation is
  far cheaper than its LOD0 mesh — it can be cached for every loaded chunk without straining
  the pool.
- The per-frame `find_active_chunks` → `mark` → `scan` → `pack` CUDA graph
  ([voxelRenderManager.cpp:984](../../src/compute/svo/voxelRenderManager.cpp:984)) disappears
  with it, and that graph is the most expensive thing in the Cubes path.
- The two representations then share one allocator, one publication protocol and one eviction
  policy, instead of the mode switch having to clear one and rebuild the other
  (`clearInactiveRepresentation`).

Implementation note: the instance stream is a different element size from the vertex pool, so it
wants its own `VoxelMeshCache`-shaped pool rather than sharing the vertex one — the allocator
itself is element-agnostic (it counts *elements*, not bytes) and can be reused as-is.

**R3 — Page index reuse under the arena.** `SvoManager` already splits `retirePage()` from
`releasePageIndex()` for exactly this reason
([svoManager.h:252-272](../../src/compute/svo/svoManager.h:252)), and `VoxelStreamer` defers by
`pageReuseDelayTicks = 4`. The arena must defer by **event**, not by tick count: a bake job is
not bounded by frames the way extraction is.

**R4 — Encoder reentrancy.** One `d_bitstreamBuffer`, one set of scratch buffers, one stream.
Two concurrent jobs silently corrupt each other's bitstreams — and the corruption surfaces as a
*decode* failure in a different chunk, minutes later. Serialise or instance.

**R5 — Streamer/bake collision.** `VoxelStreamer::loadChunks()` stamps placements into pages on
its own stream while a bake writes the same pages. `fenceAgainst()` exists and is documented
([voxelStreamer.h:138-152](../../src/compute/svo/voxelStreamer.h:138)); the bake pipeline must
call it, and the streamer must in turn learn about the arena (it currently materialises pages
directly).

**R6 — Stale-record publication ordering.** If a job's publish races the record-table read that
builds the indirect args, a draw can reference a freed block. Publication must happen at a
single, defined point at the top of the frame, before `addToGraph()`.

**R7 — LOD cracks become permanent.** Neighbouring chunks at different LODs already crack; today
the assignment shifts every frame with the camera so it reads as shimmer. Cached, it becomes a
*stable* visible seam. Not a blocker — the existing seam-pinning machinery for the 2.5D/3D
boundary ([voxelRenderManager.cpp:569-633](../../src/compute/svo/voxelRenderManager.cpp:569))
is the precedent for the fix — but it will be reported as a regression the day this ships.

---

## 5. Implementation status

| # | Step | Status |
|---|---|---|
| 1 | **Drop the index buffer.** `mc_shell_generate_kernel` takes a null index pointer; the cache draws non-indexed. | **Done** |
| 2a | **`MeshBlockAllocator`** — segregated free lists, 1.25× classes, measured table. | **Done**, 7 unit tests |
| 2b | **`VoxelMeshCache`** — shared pool, record table, deferred-free keyed on the D3D12 fence, LOD selection with coarsening fallback. | **Done** |
| 2c | **Per-chunk `ExecuteIndirect` draw path** in `IndirectVoxelPass`, fed from `buildDrawLists()`. | **Not started** — see below |
| 3 | **Bake-on-edit**: `VoxelBakePipeline`, job queue, halo, coalescing, event chain. Density still fully resident. | **Done**, 7 integration tests |
| 4 | **Density arena + `SVO_PAGE_COMPRESSED`**, plus the cached Cubes representation from R2. | Not started |
| 5a | **The tiered store for L2/L3** — `compute::streaming`, packet space, disk store, async I/O pool, RAM staging cache, VRAM ring, waterfall coordinator. Live in the editor with a metrics panel. | **Done**, 83 unit tests — see [packetStreaming/design.md](../packetStreaming/design.md) |
| 5b | **Codec in**: decoder stream/scatter fixes, encoder stream parameter, hot-chunk pinning, debounced encode — feeding 5a's packets into `SvoManager`'s pages. | Not started |

**Step 5 split, and what changed about §3.1.** The memory hierarchy in §3.1 assumed a per-chunk host arena keyed by `macroIdx`. It is now a **packet** hierarchy: chunks are grouped 4×4×4 and the packet is the unit of encode, store, transfer and eviction, because the encoder is a batch codec and per-chunk containers waste 36 B/chunk and forbid batched decode (§3.3.5 predicted exactly this). The `CompressedChunk` record in §3.1 is superseded by `VoxelPacket`; the "VRAM hot ring" §3.1 defers as a later optimisation is implemented as `VramPacketManager`.

What 5a does **not** do is decode. It moves opaque payloads between tiers and nothing consumes them yet, which is deliberate: the residency machinery is worth having correct and observable before the density path depends on it.

**Why 2c is deliberately last of the built pieces.** Everything above it is verifiable headless:
the allocator's invariants are arithmetic, and the pipeline's output is checked against the
mesher's own count for the same chunk and LOD. The draw path is the one part whose correctness is
"does the picture look right", which no unit test in this repo can answer. Wiring it in the same
pass as the pieces underneath it would mean a visual bug and a logic bug arriving together with
no way to tell them apart. The pieces it needs are all in place:

```cpp
cache.buildDrawLists(camVoxX, camVoxY, camVoxZ, config.lodMinDist, config.lodMaxDist);
for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
    for (const MeshDrawItem& item : cache.drawList(lod)) {
        // D3D12_DRAW_ARGUMENTS{ item.vertexCount, 1, item.firstVertex, 0 }
    }
}
```

The remaining work is: pack those into an upload-heap argument buffer (or have a CUDA kernel
compact them, which buys GPU frustum culling), one `ExecuteIndirect` per LOD because each LOD
needs its own world matrix from `getWorldMatrix(lod)`, and a mode flag on `VoxelRenderManager`
selecting the cache over `extractSmoothMesh()`.

---

## 6. Open questions

1. ~~**Measured *V***~~ — **answered: 7,716 vertices per surface chunk at LOD0**, 592 KiB per
   chunk across all three LODs. See §3.5.
2. ~~**Cubes render mode** under non-resident density~~ — **answered: cache it like a LOD.**
   See R2.
3. **Is the CSG registry the authority indefinitely,** or is a freeform sculpt brush planned?
   The answer changes whether L2 eviction may discard data (§3.4). Still open, and it is the one
   that most changes Phase 3.
4. **Compression ratio on production geometry.** The existing benchmark
   (`VolumetricBenchmarkTest.HeightmapTerrain`) reports **11.76×** on synthetic heightmap terrain
   — 32 KiB per chunk down to ~2.7 KiB — which puts a 327,680-chunk world at roughly 900 MiB of
   host RAM. That is affordable but not negligible, and it is synthetic: real terrain carries
   caves and modifier detail the benchmark's shell does not.
5. **Should the bake batch its meshing launches?** The pipeline currently issues extract + count +
   scan + generate per (chunk, LOD) — about 100 launches for a 32-chunk job at three LODs. It has
   not shown up in a profile yet, and batching needs a per-chunk segmented scan, so it is noted
   rather than done.

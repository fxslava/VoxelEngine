# 02 — Procedural generation, voxelization, compression

## The layer model

The world is a stack of **layers**, each either *procedural* (a live CSG subtree) or
*frozen* (a baked `VoxelLayer` holding compressed sectors). A layer carries a blend mode
(`Union` / `Subtract` / smooth variants), a blend radius and an order.
`[confirmed]` — `core::VoxelLayerComponent`, `svo::VoxelLayerDesc`
(`src/compute/svo/voxelLayer.h:29-79`).

```mermaid
graph TD
    subgraph "Live half: the CSG tree"
        N1["primitive: Sphere/Box/Rock/Cave"]
        N2["operator: Union / Subtract / Smooth*"]
        N3[procedural layer root]
        N1 --> N2 --> N3
    end
    subgraph "Frozen half: VoxelLayerRegistry"
        L1[VoxelLayer A .voxel]
        L2[VoxelLayer B in-memory]
    end
    COMP["DensityCompositor::blendChunk"]
    N3 --> COMP
    L1 --> COMP
    L2 --> COMP
    COMP --> PAGE[one 32^3 density page]
```

`[confirmed]` — `src/compute/svo/densityCompositor.h`,
`src/compute/svo/voxelGenerationSource.cpp`.

The compositor is what makes the global arena **output**, not input: a `VoxelLayer` owns
its own bitstreams and its own unpack cache, and the shared page it writes into is the
composited result.

## A density byte is a distance

`densityQuantise(d, band)` maps a signed distance to `clamp(127 - (d/band)*127, 0, 255)`,
positive `d` being outside. The isovalue is `> 127`; `127` exactly counts as *outside*.
`[confirmed]` — `src/kernels/density_csg.cuh:8-15` (device) and its host mirror
`densityFromDistance` / `densityToDistance` in `src/compute/svo/rockContracts.h:19-42`,
held together by comment contract rather than by `static_assert`. The band is
`kDensityBandVoxels = 2.0f` voxels. Asserted by `tests/suites/test_density_band.cpp`.

The isovalue lives in **three** places that must agree: `DENSITY_ISOVALUE`
(`density_csg.cuh`), `MC_ISOVALUE` (`src/kernels/mc.cu`) and `kDensityIsovalue`
(`rockContracts.h`). The first decides what a density byte means, the second decides
where the mesher cuts. `[confirmed]`

Consequence worth keeping in mind: **a page of all-zero bytes proves emptiness**, and a
page whose maximum is under 127 says how far the surface got:
`(127 - max)/127 * band` metres. That is the only thing that distinguishes "the mesher
failed" from "the surface passes between two samples of this cascade".

## CSG compilation and the overflow rule

`compileCsgProgram(tree, chunkQuery)` culls leaves against the query box and emits a flat
`CsgProgram` (leaves, ops, stack). It can fail three ways, and **two of them mean opposite
things**:

| flag | meaning |
|---|---|
| `isEmpty` / `isBaseOnly` | nothing of this tree reaches the box — genuinely air |
| `overflowed` | too much of it does — exceeded `kCsgMaxLeaves` (32), `kCsgMaxOps` (128) or `kCsgMaxStack` (8) |

`[confirmed]` — `src/compute/svo/csgCompiler.h:8-25`.

Reading `overflowed` as `isBaseOnly` deleted the far field of every dense scene: a coarse
cascade's query box is `2^lod` times wider than a chunk's, so it captures `2^lod` times as
many primitives and overflows first. The fix is `compileCsgPageProgram`, which **halves
the query box until every piece fits** and never drops one. Because the compiler culls by
overlap, the pieces partition the page exactly, for any tree, with no union-only
assumption. `[confirmed]` — `src/compute/svo/csgCompiler.h:53-79`,
`CsgEvaluator::evaluateSubdivided`, `kMaxPiecesPerChunk = 64`.

A piece still over budget at a single voxel is marked `truncated` — approximate density,
never missing. `CsgEvaluator::DispatchStats::truncated` **should be zero**; a nonzero
value means the leaf budget is too small for the scene's primitive density.

## The offline bake (voxelization)

```mermaid
sequenceDiagram
    participant UI as Main thread
    participant VT as VoxelizeTask (worker)
    participant OV as OfflineVoxelizer
    participant SE as SectorEncoder
    participant L as pendingLayer (VoxelLayer)

    UI->>UI: beginVoxelize - snapshot CsgTree, compute footprint, create pendingLayer
    UI->>VT: start(cuda, voxelizer, tree copy, desc)
    VT->>VT: cuCtxSetCurrent(context)
    loop every cascade, every sector
        VT->>OV: voxelizeSector - CsgEvaluator into private scratch
        OV->>SE: begin(request, m_stream) then drain()
        SE->>L: sink writes container into SectorBitstreamStore
    end
    VT->>UI: state = Done
    UI->>UI: tickVoxelize - poll, settle, stampLayerTopology, register layer
```

`[confirmed]` — `src/compute/svo/voxelizeTask.cpp`,
`src/editor/editorVoxelWorld.cpp:1861-1980`, `src/editor/voxelizeService.cpp`.

Four properties hold the design together:

1. **The bake is an injector, not an allocator.** It writes to its own private scratch
   and to the durable store, and never touches `DensityPager`, `UnifiedPagePool` or a
   `VoxelLayerCache`. The only main-thread act at completion is *publication*: stamping
   the page keys `SVO_PAGE_L2_AVAILABLE` so a later fault knows there is something to
   fetch. `[confirmed]` — the rule is `ARCHITECTURE_ROADMAP.md` rule 1/2; the code path
   matches (`OfflineVoxelizer` owns `m_dScratch`, `m_csg`, `m_encoder`, `m_stream`).
2. **The layer is not in the registry until the bake completes.** The worker writes into
   `pendingLayer`, an object no other thread can reach; publication is the handoff.
   `[confirmed]` — `src/editor/editorVoxelWorld.cpp:1948-1975`. This is what makes the
   worker's writes to `SectorBitstreamStore` (plain host containers) race-free.
3. **Sectors stream out as they are encoded.** Nothing accumulates a whole layer in RAM.
   `[confirmed]` — `SectorSink` / `sectorStoreSink`.
4. **A bake writes every cascade**, LOD0 through `SVO_MAX_LODS-1`. Coarse levels are
   never re-derived at runtime for a voxelized layer. `[confirmed]` —
   `OfflineVoxelizeStats::written[SVO_MAX_LODS]` and the per-cascade footprint boxes.

Two UUIDs are in play per bake — the **source** layer being consumed and the **baked**
layer being minted. Handing the wrong one to the completion callback destroys the wrong
subtree.

## The WaveCA codec

The compression is a GPU cellular-automaton scheme: extract the 6-connected *shell* of
each connected component, store seeds plus a wave payload, and reconstruct by flood.

### Encode (per 64-chunk container)

```mermaid
graph LR
    D[dense 32^3 density pages] --> A
    A[classify_and_seed_volumes_kernel<br/>shell masks + volume records + seeds]
    A --> B[compact_seeds_kernel<br/>after exclusiveScan of seed counts]
    B --> C[mega_cellular_encoder_kernel_256<br/>wave payload per chunk]
    C --> E[compute_chunk_sizes_kernel]
    E --> F[exclusiveScan of chunk sizes]
    F --> G[pack_bitstream_kernel_optimized<br/>header + TOC + payload]
```

`[confirmed]` — `VoxelEncoder::encodeVolumetric` / `encodeAndPack`,
`src/compute/cuda/voxelEncoder.cpp:146-260`; kernels in `src/kernels/voxel_encoder.cu`.
An older seed path (`find_ca_seeds_ccl_fixed_kernel`, an in-shared-memory connected
component labelling over `32^3` uint16 labels) still exists behind
`generateSeedsOnGpu`.

### Container format

```
VoxelBitstreamHeader (24 B)  chunkCount, totalSizeBytes, reserved[2], occupancyLo/Hi
VoxelChunkTOCEntry   (20 B)  x, y, z, dataOffset, seedCount, payloadCount   x chunkCount
payload...
```

`[confirmed]` — `src/compute/cuda/voxelCodec.h`. Hard limits:
`kVoxelMaxChunksPerContainer = 64` (occupancy is a `uint64_t`),
`MAX_SEEDS_PER_CHUNK = 4096`, `PAYLOAD_CAPACITY = 32768 + 1024`,
`MAX_VOLUMES_PER_CHUNK = 2048`. Overflow counters exist for all four.

Formats are tagged: `VOXEL_FORMAT_CA`, `VOXEL_FORMAT_UINT4_TILE`, `VOXEL_FORMAT_RAW`,
with magic `0x4357` and a version window `[2, 2]`.

### Decode

`SectorDecoder::decode(SectorDecodeRequest)` takes bytes from **either** a host pointer
**or** a `CUdeviceptr` already in VRAM, plus:

- `chunkMask` — which of the container's chunks to decode, **indexed by TOC position**
  (the t-th set bit of occupancy), not by sector slot. A cleared bit is skipped on the
  GPU: not decompressed and not written.
- `cacheKey` — names the container in `GpuBitstreamCache`, so a second decode of the
  same sector uploads nothing.
- `pageIndices` — dense over the *set* bits of `chunkMask`; the kernel ranks its own bit
  to find its entry.

`[confirmed]` — `src/compute/svo/sectorCodec.h:100-140`.

The `deviceContainer` path is explicitly the **DirectStorage seam**: the decoder already
reads its input from a `CUdeviceptr` owned by `GpuBitstreamCache`, so a DMA straight from
NVMe can replace the CPU-staged upload without any consumer noticing. `[confirmed]` —
the comment at `src/compute/svo/gpuBitstreamCache.h:33-44`. **Nothing implements
DirectStorage today.** `[confirmed]` by grep.

### Codec correctness

The codec is **LOD-blind**: the kernels take no cascade parameter. A "scrambled LOD"
artifact was measured to survive a bypass run, so the codec is not its cause. There is a
process-wide bypass switch (`setSectorCodecBypass`) that forces `VoxelStorageMode::Raw`.

`VoxelStorageMode` is `{Compressed, Raw, Inherit}` and is a **per-request** choice;
`Inherit` resolves against `OfflineVoxelizer::setCompressionEnabled()`, never against the
debug bypass. `[confirmed]` — `src/compute/svo/offlineVoxelizer.h:107-112`, and the
resolved mode travels with the result into `VoxelLayerDesc::storage`.

## Runtime density write-back

`DensityPager::writeDurableChunk` encodes a **single** page as a one-chunk container and
puts it into the store with `BitstreamClass::Durable`, then erases the corresponding
sector page so the sector tier cannot answer with stale bytes. `[confirmed]` —
`src/compute/svo/densityPager.cpp:478-512`. This is the path a sculpt/edit takes to
become permanent.

`encodeSectorNow` is the batched form — one container per 4x4x4 sector, which is where
the `sectorChunks / sectorEncodes` ratio comes from (1.0 means per-chunk banking,
64 means the batch is working).

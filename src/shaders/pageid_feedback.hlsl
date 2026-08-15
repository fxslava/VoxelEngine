#include "common.hlsli"

// ============================================================================
// PAGE ID FEEDBACK -- WHICH MACRO-CHUNKS ARE ACTUALLY ON SCREEN
//
// One thread per 8x8 screen tile, so the whole pass costs 1/64th of the frame's
// pixels. Each thread reads ONE pixel of the tile -- the one the jitter picks --
// resolves its world position to a macro-chunk index, and writes that index to a
// tightly packed uint buffer the CPU reads back a few frames later.
//
// ── WHY THIS READS THE G-BUFFER INSTEAD OF BEING PART OF THE DRAW ───────────
//
// The obvious design is to have the voxel draw emit its own chunk id. It cannot,
// cheaply: the cached mesh path is one ExecuteIndirect per LOD over a plain
// D3D12_DRAW_ARGUMENTS, with no root constant and no per-chunk binding, and that
// is the whole reason it is one call rather than a CPU loop. Giving it a chunk id
// means either a new command signature with a root constant or a sixth vertex
// attribute on a 60-byte vertex times the entire mesh pool.
//
// The G-buffer already carries the world position of every visible surface, and a
// world position IS a chunk id after two multiplies. So this pass costs one
// dispatch and changes nothing about how anything is drawn.
//
// ⚠️ IT CANNOT TELL VOXEL SURFACES FROM ANY OTHER GEOMETRY, and the grid bounds
// test below is the only filter. A mesh standing inside the voxel world's box
// therefore marks the chunk behind it as seen. That is the harmless direction: a
// chunk wrongly marked seen stays resident a while longer, whereas a chunk
// wrongly marked unseen gets evicted while it is on screen. Every judgement in
// this file leans the same way.
//
// ── THE JITTER, AND WHAT IT IS FOR ──────────────────────────────────────────
//
// Sampling the same pixel of every tile each frame would miss anything smaller
// than 8x8 pixels on screen forever -- and a chunk that is 8 pixels across is a
// chunk in the far distance, which is exactly where a paging system is deciding
// what to throw away. A Halton (2,3) offset moves the sample point around the
// tile so that over a few dozen frames the union of samples covers every pixel.
//
// It is a GRID jitter, not the sub-pixel kind TAA uses: the point is to hit a
// different pixel, not a different position within one.
// ============================================================================

// b0, via PushConstants:
//   vbIdx     -- SRV index of GBuffer_WorldPos
//   chunkId   -- UAV index of the feedback buffer
//   materialId-- jitter, x in the low 16 bits and y in the high 16
//   extraData -- tile counts, x in the low 16 bits and y in the high 16

/// No chunk. Distinct from macro-chunk 0, which is a perfectly good chunk --
/// the same distinction kInvalidSlot draws on the host side.
static const uint kNoPage = 0xFFFFFFFFu;

[numthreads(8, 8, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID)
{
    const uint tilesX = extraData & 0xFFFFu;
    const uint tilesY = extraData >> 16;
    if (tid.x >= tilesX || tid.y >= tilesY) return;

    const uint outIndex = tid.y * tilesX + tid.x;

    const uint2 jitter = uint2(materialId & 0xFFFFu, materialId >> 16);
    const uint2 pixel  = uint2(tid.x * 8u + jitter.x, tid.y * 8u + jitter.y);

    const float4 worldPos = Textures[vbIdx][pixel];

    // w is 1.0 wherever any G-buffer pass wrote, and the clear leaves 0. So this
    // is "nothing was drawn here", which is the sky and the majority of a typical
    // frame's tiles.
    if (worldPos.w <= 0.0f)
    {
        RWUintBuffers[chunkId][outIndex] = kNoPage;
        return;
    }

    const float chunkSize = voxelSize * (float) voxelPageSize;
    const int3  chunk     = (int3) floor((worldPos.xyz - worldMin) / chunkSize);

    // Signed comparison on purpose: a surface behind the world origin gives a
    // negative chunk coordinate, and casting that to uint before the test would
    // wrap it to something enormous that still passes an upper-bound check.
    if (any(chunk < 0) || chunk.x >= (int) gridDimensions.x ||
        chunk.y >= (int) gridDimensions.y || chunk.z >= (int) gridDimensions.z)
    {
        RWUintBuffers[chunkId][outIndex] = kNoPage;
        return;
    }

    // The page table's own indexing: y-major, then z, then x. Spelled out rather
    // than shared because the host side computes it in C++ and the two must be
    // read together -- see DensityPager::macroIndex().
    RWUintBuffers[chunkId][outIndex] = (uint) chunk.y * gridDimensions.x * gridDimensions.z
                                     + (uint) chunk.z * gridDimensions.x
                                     + (uint) chunk.x;
}

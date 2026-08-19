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

// ============================================================================
// ⚠️ A FEEDBACK ENTRY IS NOW A (CHUNK, CASCADE) PAIR, BITPACKED
//
// "Chunk 4,102 is on screen" tells the arena to keep that chunk's density. It
// does not say WHICH OF ITS THREE CASCADES the frame actually wanted, which is
// the question the bake scheduler and the coarse page tables both need
// answering -- and answering it from the CPU means re-deriving a distance the
// GPU already had in a register.
//
// So the value is `(lod << 28) | macroIdx`:
//
//   bits 0..27   macro-chunk index -- 268 million chunks, against the editor
//                world's 327,680 and a 32,768-page pool. Nothing is close.
//   bits 28..31  cascade, 0..10 as of the deep chain. 0xF is the no-page
//                nibble, which is what makes the old kNoPage == 0xFFFFFFFF
//                sentinel keep working unchanged: it is simply the invalid
//                chunk at the invalid cascade. Deepening the chain from three
//                cascades to eleven changed no bit of this layout.
//
// These four lines are mirrored in src/core/pageIdFeedback.h, which is the host
// side and carries the reasoning. Two files rather than one because HLSL and
// C++ cannot share a header here, exactly as with svo_page_state.cuh.
// ============================================================================
static const uint kPageIdChunkBits = 28u;
static const uint kPageIdChunkMask = (1u << kPageIdChunkBits) - 1u;

/// No chunk. Distinct from macro-chunk 0, which is a perfectly good chunk --
/// the same distinction kInvalidSlot draws on the host side.
static const uint kNoPage = 0xFFFFFFFFu;

uint PackPageId(uint macroIdx, uint lod)
{
    return (lod << kPageIdChunkBits) | (macroIdx & kPageIdChunkMask);
}

// ============================================================================
// WHICH CASCADE THIS PIXEL WANTS
//
// The same bands buildDrawLists() groups chunks by, evaluated per pixel: a
// chunk inside lodMaxWorld0 of the camera is drawn at LOD0, and so on outward.
// It is the DESIRED cascade rather than the one currently on screen, and that
// is the useful one -- a chunk drawn coarse because its fine block was never
// baked should report that it wants the fine one, or the feedback loop would
// confirm the very state it is supposed to correct.
//
// RADIAL distance, not view depth, because that is what the CPU groups by. The
// dither in voxel_shell.hlsl uses view depth for a reason that does not apply
// here (it has no camera position and cannot afford a per-chunk constant); this
// pass has both.
//
// Bands that have never been published read as zero, and a zero-length LOD0
// band would put every pixel at the coarsest cascade. So an unpublished table
// falls back to LOD0 -- the direction that over-reports detail, which costs a
// bake and never hides one.
//
// ⚠️ A LOOP RATHER THAN A CHAIN OF COMPARES, BECAUSE THERE ARE ELEVEN OF THEM.
// The three-cascade version was three `if`s and read fine; eleven would be a
// wall no one checks against the host's table. The loop also handles the
// TRUNCATED table for free: a build whose deeper cascades were never brought up
// publishes zeros past the last live band, and the `<= 0` test below stops
// there and answers with that band rather than falling off the end into the
// coarsest cascade the packing allows.
// ============================================================================
static const uint kPageIdCascades = 11u;

uint DesiredLodFor(float3 worldPos)
{
    if (LodMaxWorld(0u) <= 0.0f) return 0u;

    const float d = length(worldPos - voxelCameraPos);

    for (uint lod = 0u; lod < kPageIdCascades; ++lod)
    {
        const float edge = LodMaxWorld(lod);

        // A zero edge is the end of the published table, not a band of zero
        // width. Everything past it belongs to the last cascade that was
        // published, which is this one's predecessor -- or this one, when the
        // table stopped at cascade 0 and the guard above already returned.
        if (edge <= 0.0f) return lod > 0u ? lod - 1u : 0u;
        if (d <= edge)    return lod;
    }

    return kPageIdCascades - 1u;
}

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

    const uint lod = DesiredLodFor(worldPos.xyz);

    // ════════════════════════════════════════════════════════════════════════
    // THE ENTRY NAMES THE PAGE THAT CASCADE ACTUALLY HAS, WHICH IS NOT ALWAYS
    // A CHUNK.
    //
    // Under the uniform-page migration a coarse cascade's page table is indexed
    // by GROUP -- 2x2x2 chunks at LOD1, 4x4x4 at LOD2, 1024^3 at LOD10 -- so
    // "chunk 4,102 wants LOD2" names an index that cascade's table does not
    // have. The host would
    // then either look it up in the wrong table or, worse, look it up in the
    // RIGHT table and get whichever group happens to sit at that index, marking
    // a region on the other side of the world as visible.
    //
    // The group grid is CEIL division, matching coarseGridFor() exactly. A world
    // whose axis is not a multiple of the span has one extra group at the
    // maximum corner covering mostly nothing, and flooring here would fold the
    // final chunks into the previous group -- reporting the wrong page for a
    // strip of world at the far edge.
    //
    // The mask is zero on the pre-migration path, where this reduces to the
    // macro index at every cascade exactly as it did.
    // ════════════════════════════════════════════════════════════════════════
    uint pageIdx;
    if ((coarseCascadeMask & (1u << lod)) != 0u)
    {
        const uint span = 1u << lod;
        const uint3 groups = (gridDimensions + span - 1u) / span;
        const uint3 g = (uint3) chunk / span;

        pageIdx = g.y * groups.x * groups.z + g.z * groups.x + g.x;
    }
    else
    {
        // The page table's own indexing: y-major, then z, then x. Spelled out
        // rather than shared because the host side computes it in C++ and the
        // two must be read together -- see DensityPager::macroIndex().
        pageIdx = (uint) chunk.y * gridDimensions.x * gridDimensions.z
                + (uint) chunk.z * gridDimensions.x
                + (uint) chunk.x;
    }

    RWUintBuffers[chunkId][outIndex] = PackPageId(pageIdx, lod);
}

// ============================================================================
// THE DEDUPLICATION PASS -- WHY THE CPU SHOULD NOT SEE 32,400 TILES
//
// At 1920x1080 the raw feedback buffer is 240x135 = 32,400 entries, 127 KiB
// copied to host memory every frame, and the overwhelming majority of it is
// duplicates: a chunk 32 metres across covers hundreds of tiles, and the sky
// covers most of the rest. DensityArena::noteVisible() then pays a hash lookup
// for every one of them -- ~32,000 lookups a frame to learn a few thousand
// facts, and (visibleHits + visibleMisses) in the arena's own stats has been
// saying so all along.
//
// This turns it into a compact unique list before the copy. An open-addressed
// hash table in a UAV, linear probing, one InterlockedCompareExchange per
// insertion attempt; the thread that WINS a slot is the one that appends the id
// to the output list. Every other thread naming the same (chunk, cascade) does
// one atomic and stops.
//
// ⚠️ THE TABLE MUST BE CLEARED EVERY FRAME, and the clear is a dispatch rather
// than a ClearUnorderedAccessViewUint because the latter needs both a
// shader-visible and a non-shader-visible descriptor for the same resource and
// this pass has only the bindless one.
//
// ⚠️ AND THE OUTPUT IS ALLOWED TO OVERFLOW. A frame that somehow names more
// unique pairs than the list holds keeps the first kMaxUnique and drops the
// rest, because the alternative -- growing the buffer mid-frame -- is not
// available and refusing outright would blind the arena entirely. Dropping is
// safe in the direction that matters: a chunk that is not reported is merely
// not refreshed, and the working-set lock and the heat ranking both degrade
// gracefully. The count is reported so the host can say the buffer is too
// small rather than silently believing a truncated frame.
//
// b0, via PushConstants, for BOTH entry points below:
//   vbIdx      -- UAV index of the raw per-tile feedback buffer
//   chunkId    -- UAV index of the hash table
//   materialId -- UAV index of the output list ([0] is the count)
//   extraData  -- tile count in the low 16 bits is NOT enough; see below
// ============================================================================

/// Slots in the probe table and entries in the output list. Powers of two, so
/// the modulo is a mask. 8192 unique (chunk, cascade) pairs is far more than a
/// 1080p frame of 32-metre chunks can name -- a chunk has to cover at least one
/// 8x8 tile to appear at all, so the hard ceiling is the tile count itself.
static const uint kPageIdHashSlots = 8192u;
static const uint kPageIdMaxUnique = 4096u;
static const uint kPageIdMaxProbes = 32u;

uint PageIdHash(uint value)
{
    // Wang / Jenkins 32-bit integer hash. The low bits of a macro index are the
    // X coordinate, so an identity hash would put a whole row of chunks in
    // consecutive slots and turn linear probing into a linear scan.
    value = (value ^ 61u) ^ (value >> 16);
    value += value << 3;
    value ^= value >> 4;
    value *= 0x27D4EB2Du;
    value ^= value >> 15;
    return value;
}

[numthreads(64, 1, 1)]
void CSDedupClear(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x < kPageIdHashSlots) RWUintBuffers[chunkId][tid.x] = kNoPage;

    // Thread zero also resets the output list's count. Folded in here rather
    // than given a dispatch of its own: it has to happen before the pass below
    // and after nothing, which is exactly this dispatch's contract.
    if (tid.x == 0u) RWUintBuffers[materialId][0] = 0u;
}

[numthreads(64, 1, 1)]
void CSDedup(uint3 tid : SV_DispatchThreadID)
{
    const uint tiles = extraData;
    if (tid.x >= tiles) return;

    const uint value = RWUintBuffers[vbIdx][tid.x];
    if (value == kNoPage) return;

    uint slot = PageIdHash(value) & (kPageIdHashSlots - 1u);

    for (uint probe = 0u; probe < kPageIdMaxProbes; ++probe)
    {
        uint previous = 0u;
        InterlockedCompareExchange(RWUintBuffers[chunkId][slot], kNoPage, value, previous);

        if (previous == value) return;          // somebody else already claimed it

        if (previous == kNoPage)
        {
            // We won this slot, so we are the one thread that appends. The
            // count lives at [0] and the ids follow it, so an overflowing frame
            // still reports how many it wanted.
            uint at = 0u;
            InterlockedAdd(RWUintBuffers[materialId][0], 1u, at);
            if (at < kPageIdMaxUnique) RWUintBuffers[materialId][1u + at] = value;
            return;
        }

        slot = (slot + 1u) & (kPageIdHashSlots - 1u);
    }

    // Out of probes. The pair is dropped rather than appended unconditionally,
    // because appending here is what would let one hot cluster fill the output
    // list with duplicates and push out everything else. See the note above on
    // why dropping is the safe direction.
}

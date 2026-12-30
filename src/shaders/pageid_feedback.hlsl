#include "common.hlsli"

static const uint kPageIdChunkBits = 28u;
static const uint kPageIdChunkMask = (1u << kPageIdChunkBits) - 1u;

static const uint kNoPage = 0xFFFFFFFFu;

uint PackPageId(uint macroIdx, uint lod)
{
    return (lod << kPageIdChunkBits) | (macroIdx & kPageIdChunkMask);
}

static const uint kPageIdCascades = 11u;

uint DesiredLodFor(float3 worldPos)
{
    if (LodMaxWorld(0u) <= 0.0f) return 0u;

    const float d = length(worldPos - voxelCameraPos);

    for (uint lod = 0u; lod < kPageIdCascades; ++lod)
    {
        const float edge = LodMaxWorld(lod);

        if (edge <= 0.0f) return lod > 0u ? lod - 1u : 0u;
        if (d <= edge)    return lod;
    }

    return kPageIdCascades - 1u;
}

[numthreads(8, 8, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID)
{
    const uint2 dimensions = uint2(extraData & 0xFFFFu, extraData >> 16);
    const uint2 base = tid.xy * 8u;
    if (any(base >= dimensions)) return;
    const uint outIndex = tid.y * ((dimensions.x + 7u) / 8u) + tid.x;

    // Scale each Halton phase over the valid portion of the final tile.
    // Full 8x8 tiles retain the exact original sample sequence.
    const uint2 jitter = uint2(materialId & 0xFFFFu, materialId >> 16);
    const uint2 pixel = base + jitter * min(dimensions - base, 8u) / 8u;

    const float4 worldPos = Textures[vbIdx][pixel];

    // The depth-tested cap is part of the current Vista cover even where
    // solid pages contain no marching-cubes surface. PSSection has already
    // clipped the other planes and tested solid occupancy. In particular,
    // a face of an inverted box is valid on its closed boundary.
    const bool section = any(sectionClip.xyz != 0.0f) || isolationLo.w!=0;
    const bool cap = worldPos.w == 1.25f;
    if (worldPos.w <= 0.0f || (cap && !section) ||
        (section && !cap && (worldPos.w < 1.5f || !retainedByBox(worldPos.xyz) ||
        !(dot(sectionClip, float4(worldPos.xyz, 1)) >= 0.0f))))
    {
        RWUintBuffers[chunkId][outIndex] = kNoPage;
        return;
    }

    const float chunkSize = voxelSize * (float) voxelPageSize;
    const float3 location = (worldPos.xyz - worldMin) / chunkSize;
    int3 chunk = (int3) floor(location);
    // Closed contacts at the upper world boundary belong to the last
    // in-grid page. Never clamp arbitrary outside observations to an edge.
    if(cap) chunk -= int3(location==float3(gridDimensions));
    if (any(chunk < 0) || chunk.x >= (int) gridDimensions.x ||
        chunk.y >= (int) gridDimensions.y || chunk.z >= (int) gridDimensions.z)
    {
        RWUintBuffers[chunkId][outIndex] = kNoPage;
        return;
    }

    const uint lod = DesiredLodFor(worldPos.xyz);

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
        pageIdx = (uint) chunk.y * gridDimensions.x * gridDimensions.z
                + (uint) chunk.z * gridDimensions.x
                + (uint) chunk.x;
    }

    // Never wrap an out-of-contract page index onto another tile.
    RWUintBuffers[chunkId][outIndex] = pageIdx > kPageIdChunkMask ? kNoPage : PackPageId(pageIdx, lod);
}

static const uint kPageIdHashSlots = 8192u;
static const uint kPageIdMaxUnique = 4096u;
static const uint kPageIdMaxProbes = 32u;

uint PageIdHash(uint value)
{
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

    if (tid.x == 0u) RWUintBuffers[materialId][0] = 0u;
}

[numthreads(64, 1, 1)]
void CSDedup(uint3 tid : SV_DispatchThreadID)
{
    const uint tiles = extraData;
    // A 16384-square target needs 65536 groups, one more than a
    // single dispatch axis can address.
    const uint tile = tid.y * (65535u * 64u) + tid.x;
    if (tile >= tiles) return;

    const uint value = RWUintBuffers[vbIdx][tile];
    if (value == kNoPage) return;

    uint slot = PageIdHash(value) & (kPageIdHashSlots - 1u);

    for (uint probe = 0u; probe < kPageIdMaxProbes; ++probe)
    {
        uint previous = 0u;
        InterlockedCompareExchange(RWUintBuffers[chunkId][slot], kNoPage, value, previous);

        if (previous == value) return;

        if (previous == kNoPage)
        {
            uint at = 0u;
            InterlockedAdd(RWUintBuffers[materialId][0], 1u, at);
            if (at < kPageIdMaxUnique) RWUintBuffers[materialId][1u + at] = value;
            return;
        }

        slot = (slot + 1u) & (kPageIdHashSlots - 1u);
    }

}

// Diagnostic only. Pack every depth-tested pixel at its fixed screen address
// in a suffix outside the PageID array. CSDedup reads only the prefix.
[numthreads(8, 8, 1)]
void CSRastLod(uint3 tid : SV_DispatchThreadID)
{
    const uint width = extraData & 65535u;
    const uint height = extraData >> 16;
    const uint pitch = (width + 7u) / 8u;
    if (tid.x >= pitch || tid.y >= height) return;

    uint packed = 0;
    [unroll] for (uint lane = 0; lane < 8u; ++lane) {
        const uint x = tid.x * 8u + lane;
        if (x >= width) continue;
        const float marker = Textures[vbIdx].Load(int3(x, tid.y, 0)).w;
        if (marker <= 1.5f) continue;
        const uint tag = uint(round(max(0.0f, marker - 2.0f) * 16.0f));
        packed |= ((tag >= 1u && tag <= 11u) ? tag : 15u) << (lane * 4u);
    }
    RWUintBuffers[chunkId][materialId + tid.y * pitch + tid.x] = packed;
    // Measure visible geometry before brush/UI overlays. Reuse the optional
    // LOD readback and its fence without stalling the editor for screenshots.
    if (tid.x == 0 && tid.y == 0) {
        uint4 sampleBits = asuint(Textures[vbIdx].Load(int3(width / 2, height / 2, 0)));
        uint offset = materialId + height * pitch;
        [unroll] for (uint i = 0; i < 4; ++i)
            RWUintBuffers[chunkId][offset + i] = sampleBits[i];
    }
}
